#!/bin/bash
# Usage:  bash aws/start_ednet_dashboard.sh     then open http://<EC2-public-IP>:8501
source venv/bin/activate
pkill -f streamlit || true
nohup streamlit run dashboard/ednet_app.py --server.port 8501 --server.address 0.0.0.0 \
  --server.headless true > dashboard.log 2>&1 &
echo "Dashboard running. Open: http://$(curl -s http://checkip.amazonaws.com):8501"
