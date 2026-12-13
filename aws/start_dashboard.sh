#!/bin/bash
# Starts the dashboard in the background. Open http://<EC2-public-IP>:8501
# Usage:  bash aws/start_dashboard.sh <your-bucket-name>
set -e
BUCKET=$1
source venv/bin/activate
[ -n "$BUCKET" ] && aws s3 sync s3://$BUCKET/results/ results/
nohup streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0 \
  --server.headless true > dashboard.log 2>&1 &
echo "Dashboard running. Open: http://$(curl -s http://checkip.amazonaws.com):8501"
