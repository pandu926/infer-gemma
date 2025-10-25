#!/bin/bash
set -e

echo "=========================================="
echo "Starting Gemma 3 1B Web Interface"
echo "=========================================="

# Activate virtual environment
source venv/bin/activate

# Run Flask app
python3 app.py
