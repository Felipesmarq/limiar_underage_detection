# API de inferência (spec 008): serve o champion do MLflow (só o MLP; o backbone fica no edge).
FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HOME=/tmp

RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
COPY api/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --uid 10001 --no-create-home api

WORKDIR /app
# O pyfunc do modelo importa limiar.serving e limiar.models; como o pacote `limiar` já está
# importado pela API, esses submódulos precisam existir aqui.
COPY src/limiar/__init__.py src/limiar/settings.py src/limiar/config.py /app/limiar/
COPY src/limiar/api /app/limiar/api
COPY src/limiar/serving /app/limiar/serving
COPY src/limiar/models /app/limiar/models
COPY src/limiar/evaluation/__init__.py src/limiar/evaluation/operating_point.py /app/limiar/evaluation/

USER api
EXPOSE 8000
CMD ["python", "-m", "limiar.api"]
