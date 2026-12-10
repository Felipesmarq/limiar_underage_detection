# Edge simulado (spec 005): N totens num processo, um encoder FaRL/CLIP compartilhado, PyTorch CPU.
FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    LIMIAR_DATA_DIR=/data \
    LIMIAR_CONTRACTS_DIR=/contracts/mqtt

RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
COPY embedded/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --uid 10001 --no-create-home edge

WORKDIR /app
COPY src/limiar/__init__.py src/limiar/settings.py /app/limiar/
COPY src/limiar/edge /app/limiar/edge
COPY src/limiar/embeddings /app/limiar/embeddings
COPY src/limiar/ingestor/__init__.py src/limiar/ingestor/validation.py /app/limiar/ingestor/
COPY src/limiar/bootstrap/__init__.py src/limiar/bootstrap/faces.py src/limiar/bootstrap/sources.py src/limiar/bootstrap/sources.json /app/limiar/bootstrap/

USER edge
CMD ["python", "-m", "limiar.edge"]
