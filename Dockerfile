FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY db ./db
COPY src ./src
COPY mockpipedrive ./mockpipedrive
COPY dashboard ./dashboard
COPY web ./web
COPY tests ./tests
COPY pyproject.toml ./
ENV PYTHONPATH=/app/src:/app PYTHONUNBUFFERED=1
