#!/bin/sh
set -e

# Start Ollama server in background
ollama serve &
SERVER_PID=$!

# Wait for server to become responsive
echo "Waiting for Ollama daemon to start..."
while ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; do
    sleep 1
done
echo "Ollama daemon is running."

# If a custom Modelfile is present in /models, register the model
if [ -f "/models/Modelfile" ]; then
    echo "Found /models/Modelfile. Creating model 'cardio-qwen'..."
    cd /models
    ollama create cardio-qwen -f Modelfile
    echo "Model 'cardio-qwen' created successfully."
else
    echo "No custom Modelfile found in /models. Checking if cardio-qwen exists or pulling fallback..."
    # Optionally pull a small fallback model if needed, or let user create via API
fi

# Keep container alive by waiting for the background server
wait $SERVER_PID