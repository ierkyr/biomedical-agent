FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (separate layer, so code changes don't force a reinstall)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code only - NOT data/ or models/ (large, lab-provided; mount at runtime instead)
COPY src/ src/

ENV PYTHONUNBUFFERED=1
# Must be overridden at `docker run`/compose time to wherever Ollama actually runs
ENV OLLAMA_HOST=http://host.docker.internal:11434

EXPOSE 8501

CMD ["streamlit", "run", "src/app.py", "--server.address=0.0.0.0"]
