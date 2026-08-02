#!/bin/bash
set -e
cd "$(dirname "$0")/dashboard"
if [ ! -d venv ]; then python3 -m venv venv; fi
source venv/bin/activate
pip install -q -r requirements.txt
[ -f .env ] || cp ../.env.example .env
echo "Starting ExplainAI Studio dashboard on http://localhost:8501 ..."
streamlit run app.py
