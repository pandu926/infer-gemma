#!/bin/bash
set -e

echo "=========================================="
echo "Starting Gemma 3 1B CLI"
echo "=========================================="

# Activate virtual environment
source venv/bin/activate

# Run CLI
python3 inference.py
