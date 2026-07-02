FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY pumpwatch/ ./pumpwatch/
COPY config.yaml ./

RUN pip install --no-cache-dir -e .

CMD ["python", "-m", "pumpwatch.cli", "scan", "--loop", "60", "--telegram"]
