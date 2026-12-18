#!/bin/bash
# Full EdNet KT4 pipeline on EC2. Usage:  bash aws/run_ednet.sh <bucket-name>
# Expects the unzipped data in ~/ednet/kt4/KT4 and ~/ednet/contents
set -eo pipefail
BUCKET=$1
if [ -z "$BUCKET" ]; then echo "Usage: bash aws/run_ednet.sh <bucket-name>"; exit 1; fi
source venv/bin/activate
export PYTHONUNBUFFERED=1
mkdir -p ednet_output/results
LOG=ednet_output/results

# Extra 4 GB of swap so Spark cannot freeze the 4 GB machine
if ! swapon --show | grep -q /swapfile; then
  [ -f /swapfile ] || { sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile; }
  sudo swapon /swapfile
fi
free -h; df -h /

echo "1) PySpark: CSV -> partitioned Parquet + data cleaning"
if [ -f ~/ednet/parquet/kt4_clean/_SUCCESS ]; then
  echo "   clean Parquet already exists - skipping (delete ~/ednet/parquet/kt4_clean to redo)"
else
  python ednet/ednet_ingest_clean.py 2>&1 | grep --line-buffered -v WARN | tee $LOG/log_1_ingest_clean.txt
fi
rm -rf ~/ednet/parquet/kt4_raw      # free disk space: the clean copy is all we need now
df -h /

echo "2) PySpark: dropout labels + first-7-days features + EDA aggregates"
python ednet/ednet_features.py 2>&1 | grep --line-buffered -v WARN | tee $LOG/log_2_features.txt

echo "3) EDA charts"
python ednet/ednet_eda.py | tee $LOG/log_3_eda.txt

echo "4) Baseline vs proposed models, fairness, mitigation"
python ednet/ednet_train.py | tee $LOG/log_4_train.txt

echo "5) SHAP explanations"
python ednet/ednet_shap.py | tee $LOG/log_5_shap.txt

echo "6) Upload to S3"
aws s3 sync ~/ednet/parquet/kt4_clean/ s3://$BUCKET/ednet/parquet/kt4_clean/ --only-show-errors
aws s3 sync ednet_output/ s3://$BUCKET/ednet/output/ --only-show-errors
aws s3 ls s3://$BUCKET/ednet/parquet/kt4_clean/ | head -40
echo "Pipeline finished. Outputs in s3://$BUCKET/ednet/"
