# Base image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.hf_cache \
    TEMP=/app/tmp \
    TMP=/app/tmp

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create cache and temp directories
RUN mkdir -p /app/.hf_cache /app/tmp /app/models

# Copy codebase
COPY src/ ./src/
COPY data/ ./data/
COPY models/ ./models/
COPY main.py app.py generate_ppt.py validate_submission.py submission_metadata.yaml ./

# Expose Streamlit port
EXPOSE 8501

# Command to run Streamlit app
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
