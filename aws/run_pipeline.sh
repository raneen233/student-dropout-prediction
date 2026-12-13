#!/bin/bash
# Runs the whole pipeline on EC2 with data stored in S3.
# Usage:  bash aws/run_pipeline.sh <your-bucket-name>
set -e
BUCKET=$1
if [ -z "$BUCKET" ]; then echo "Usage: bash aws/run_pipeline.sh <bucket-name>"; exit 1; fi
source venv/bin/activate

echo "1) Download raw + processed data from S3"
aws s3 sync s3://$BUCKET/raw/ data/raw/
aws s3 sync s3://$BUCKET/processed/ data/processed/

echo "2) PySpark feature engineering on the click logs"
python src/spark_build_features.py

echo "3) Train, evaluate, fairness audit, mitigation"
python src/train_evaluate.py | tee results/train_log.txt

echo "4) SHAP explanations"
python src/explain_shap.py | tee results/shap_log.txt

echo "5) Upload outputs back to S3"
aws s3 sync data/processed/ s3://$BUCKET/processed/
aws s3 sync results/ s3://$BUCKET/results/
aws s3 sync models/ s3://$BUCKET/models/
echo "Pipeline finished. Outputs are in s3://$BUCKET/results/"
