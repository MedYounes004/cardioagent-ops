# Ollama-based LLM Server for CardioAgent
# Serves the fine-tuned GGUF model via Ollama REST API

FROM ollama/ollama:0.5.7

# Create model directory
RUN mkdir -p /usr/share/ollama/.ollama/models

# Copy GGUF model and Modelfile
# These should be placed in llm_finetuning/outputs/gguf/ before building
COPY gguf/model-q4_k_m.gguf /usr/share/ollama/.ollama/models/
COPY gguf/Modelfile /usr/share/ollama/.ollama/models/Modelfile

# Create the model in Ollama
RUN ollama serve & \
    sleep 5 && \
    ollama create cardio-qwen -f /usr/share/ollama/.ollama/models/Modelfile && \
    pkill ollama

# Expose Ollama API port
EXPOSE 11434

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:11434/api/tags || exit 1

# Default command
CMD ["ollama", "serve"]