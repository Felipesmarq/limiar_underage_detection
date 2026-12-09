# Ingestor MQTT -> Postgres (spec 006). Imagem enxuta: só os módulos do ingestor, sem PyTorch.
FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    LIMIAR_CONTRACTS_DIR=/contracts/mqtt

COPY ingestor/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --uid 10001 --no-create-home ingestor

WORKDIR /app
COPY src/limiar/__init__.py src/limiar/settings.py /app/limiar/
COPY src/limiar/ingestor /app/limiar/ingestor

USER ingestor
CMD ["python", "-m", "limiar.ingestor"]
