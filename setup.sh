#!/bin/bash
# setup.sh - provisions an Amazon Linux 2023 instance (c7i-flex.large) to run the semantic cache.
# Run as ssm-user from a folder containing app.py and semcache.service.
# Credentials come from the EC2 instance profile (IAM role); no keys are stored here.
set -euo pipefail

BUCKET="${BUCKET:?set BUCKET to your S3 bucket name}"
APP_DIR=/home/ssm-user/semcache

sudo dnf install -y python3-pip git
python3 -m venv /home/ssm-user/venv
/home/ssm-user/venv/bin/pip install fastapi uvicorn sentence-transformers faiss-cpu boto3 numpy

mkdir -p "$APP_DIR"
aws s3 cp "s3://$BUCKET/code/app.py" "$APP_DIR/app.py"

# Cache the embedding model once so the service can run with HF_HUB_OFFLINE=1
/home/ssm-user/venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

sudo cp semcache.service /etc/systemd/system/semcache.service
sudo systemctl daemon-reload
sudo systemctl enable --now semcache
curl -s localhost:8000/health
