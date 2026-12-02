# Servidor MLflow do Limiar (spec 010, R14): tracking + artefatos servidos pelo próprio servidor.
# A imagem oficial do MLflow não traz o driver do Postgres, por isso esta imagem própria.
# Versões fixadas no plan da spec 010, seção 6.
FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Roda com qualquer UID (user: do compose, spec R10): nada é gravado no HOME da imagem.
    HOME=/tmp

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

EXPOSE 5000
