#!/usr/bin/env bash
# build.sh — Render build script
# Installs dependencies and pre-trains the LSTM model

set -e

echo "=========================================="
echo "  Installing dependencies..."
echo "=========================================="
pip install --upgrade pip
pip install -r requirements.txt

echo "=========================================="
echo "  Generating mock data & training model..."
echo "=========================================="
python setup_mock_data.py

echo "=========================================="
echo "  Build complete!"
echo "=========================================="
