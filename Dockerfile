# Same environment as Ubuntu 22.04 (Python 3.10), CPU only.
#   docker build -t quadft .
#   docker run --rm -it -v $PWD/models:/app/models -v $PWD/results:/app/results quadft bash scripts/run_all.sh 0
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "pytest", "-q", "tests"]
