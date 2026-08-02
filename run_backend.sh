#!/bin/bash
set -e
cd "$(dirname "$0")/backend"
if [ ! -d venv ]; then python3 -m venv venv; fi
source venv/bin/activate
pip install -q -r requirements.txt
[ -f .env ] || cp ../.env.example .env
echo "Starting ExplainAI Studio backend on http://localhost:8000 ..."
uvicorn app.main:app --reload --port 8000
