
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

# Install Python dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Install CPU-only PyTorch
RUN pip install --no-cache-dir torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Copy application and model artifacts
COPY . .

EXPOSE 10000

# Start FastAPI using Render's assigned port
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000}"]
