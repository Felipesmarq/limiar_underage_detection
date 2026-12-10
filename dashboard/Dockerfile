# Dashboard em Streamlit (spec 009): lê só a API (spec 008) e os arquivos de reports/.
FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HOME=/tmp \
    LIMIAR_REPORTS_DIR=/reports

COPY dashboard/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --uid 10001 --no-create-home dashboard

WORKDIR /app
COPY src/limiar/__init__.py /app/limiar/__init__.py
COPY src/limiar/dashboard /app/limiar/dashboard

USER dashboard
EXPOSE 8501
CMD ["streamlit", "run", "/app/limiar/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
