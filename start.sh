#!/bin/bash
# Smart Traffic Flow Optimization - Single Command Start Script

echo "==================================="
echo "🚦 Smart Traffic Flow Optimization"
echo "==================================="

echo "[1/2] Building React Frontend..."
cd frontend
npm install
npm run build
cd ..

echo "[2/2] Starting FastAPI Backend..."
source venv/bin/activate
pip install -r requirements.txt
echo "Server will be available at: http://localhost:5001"
uvicorn app:app --port 5001
