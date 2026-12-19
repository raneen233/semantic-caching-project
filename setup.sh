#!/bin/bash
# setup.sh - provisions an Amazon Linux 2023 instance (c7i-flex.large) to run the semantic cache.
# Run as ssm-user from the repo folder (needs app.py, requirements.txt, semcache.service, cloudwatch-agent.json).
# Credentials come from the EC2 instance profile (IAM role); no keys are stored here.
set -euo pipefail

APP_DIR=/home/ssm-user/semcache
VENV=/home/ssm-user/venv

sudo dnf install -y python3.11 python3.11-pip git amazon-cloudwatch-agent
python3.11 -m venv "$VENV"
"$VENV/bin/pip" install -r requirements.txt

mkdir -p "$APP_DIR"
cp app.py "$APP_DIR/app.py"

# Cache the embedding model once so the service can run with HF_HUB_OFFLINE=1
"$VENV/bin/python" -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Application log file, shipped to CloudWatch Logs (/semcache/app) by the agent
sudo mkdir -p /var/log/semcache && sudo chown ssm-user /var/log/semcache
sudo cp cloudwatch-agent.json /opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json
sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl -a fetch-config -m ec2 \
  -c file:/opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json -s
sudo systemctl enable amazon-cloudwatch-agent

sudo cp semcache.service /etc/systemd/system/semcache.service
sudo systemctl daemon-reload
sudo systemctl enable --now semcache
sleep 20
curl -s localhost:8000/health
