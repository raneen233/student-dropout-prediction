#!/bin/bash
# One-time setup on a fresh Ubuntu 24.04 EC2 instance.
# Usage:  bash aws/setup_ec2.sh
set -e
sudo apt-get update -y
sudo apt-get install -y openjdk-17-jre-headless python3-venv python3-pip unzip zip curl
# Install AWS CLI v2 if it is missing:
if ! command -v aws >/dev/null; then
  (cd /tmp && curl -s "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o awscliv2.zip \
    && unzip -q -o awscliv2.zip && sudo ./aws/install && rm -rf /tmp/aws /tmp/awscliv2.zip)
fi
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
java -version
python -c "import pyspark, xgboost, shap, streamlit; print('All libraries OK')"
