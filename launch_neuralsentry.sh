#!/bin/bash

# Project NeuralSentry Unified Launcher
echo "--- Starting Project NeuralSentry Infrastructure ---"

# 1. Start the FastAPI Server in the background
echo "[1/2] Launching AI Inference Server..."
uv run uvicorn main:app --host 127.0.0.1 --port 8000 &
SERVER_PID=$!

# 2. Give the server a moment to initialize the WorkerPool
sleep 3

# 3. Launch the Dear PyGui Monitor
echo "[2/2] Opening Real-Time Dashboard..."
uv run python gui_monitor.py &
GUI_PID=$!

echo "--- System Online ---"
echo "Press Ctrl+C to shut down all components."

# Handle graceful shutdown of both processes
cleanup() {
    echo -e "\n--- Shutting down NeuralSentry ---"
    kill $SERVER_PID
    kill $GUI_PID
    exit
}

trap cleanup SIGINT

# Keep the script running to catch server logs in the terminal
wait $SERVER_PID
