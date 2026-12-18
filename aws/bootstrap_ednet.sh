#!/bin/bash
# ONE command for a fresh sandbox session: setup -> download EdNet -> full pipeline -> results ZIP in S3.
# Usage (on a new EC2 instance, inside tmux):
#   bash aws/bootstrap_ednet.sh <bucket-name>
set -eo pipefail
BUCKET=$1
if [ -z "$BUCKET" ]; then echo "Usage: bash aws/bootstrap_ednet.sh <bucket-name>"; exit 1; fi
cd ~/student-dropout-prediction
START=$(date +%s)
step() { echo; echo "===== $1  (elapsed: $(( ($(date +%s) - START) / 60 )) min) ====="; }

step "A. Install Java, Python libraries"
bash aws/setup_ec2.sh
source venv/bin/activate
pip install -q gdown

step "B. S3 bucket"
aws s3 mb s3://$BUCKET 2>/dev/null || echo "bucket already exists"

step "C. Download EdNet KT4 + Contents from Google Drive"
mkdir -p ~/ednet && cd ~/ednet
[ -d kt4/KT4 ] || { gdown 1HHZwpeqMSowWhgEu0URBQQ3FizR9o9mT -O EdNet-KT4.zip; \
                     aws s3 cp EdNet-KT4.zip s3://$BUCKET/ednet/raw_zip/ --only-show-errors; \
                     unzip -q EdNet-KT4.zip -d kt4; rm EdNet-KT4.zip; }
[ -d contents ] || { gdown 117aYJAWG3GU48suS66NPaB82HwFj6xWS -O EdNet-Contents.zip; \
                     aws s3 cp EdNet-Contents.zip s3://$BUCKET/ednet/raw_zip/ --only-show-errors; \
                     unzip -q EdNet-Contents.zip -d contents; rm -rf contents/__MACOSX; }
echo "Student files: $(ls kt4/KT4 | wc -l)"
df -h /

step "D. Full pipeline"
cd ~/student-dropout-prediction
bash aws/run_ednet.sh $BUCKET

step "E. Package results for download"
cd ~/student-dropout-prediction
rm -f ednet_results.zip
zip -qr ednet_results.zip ednet_output
aws s3 cp ednet_results.zip s3://$BUCKET/ednet/ednet_results.zip
step "ALL DONE. Download ednet_results.zip from S3: $BUCKET/ednet/  (S3 console -> tick file -> Download)"
