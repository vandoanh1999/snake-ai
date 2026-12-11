FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    clang g++ make curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Download pretrained model from GitHub Release
RUN mkdir -p models && \
    curl -fsSL \
    https://github.com/vandoanh1999/snake-ai/releases/latest/download/best.evo \
    -o models/best.evo && \
    echo "Model: $(wc -c < models/best.evo) bytes"

ENV PORT=8000
EXPOSE 8000

# Default: run Battlesnake server (override CMD for CI: make test)
CMD ["python", "src/battlesnake_server.py"]
