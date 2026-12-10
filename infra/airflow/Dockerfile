# Airflow 3.4 (spec 007) com um venv separado para o código de ML do projeto: as dependências
# do projeto (PyTorch CPU, open_clip, scikit-learn, MLflow...) não brigam com as do Airflow.
FROM apache/airflow:3.4.0-python3.11

USER root
RUN python -m venv /opt/limiar-venv \
 && /opt/limiar-venv/bin/pip install --no-cache-dir --upgrade pip \
 && /opt/limiar-venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.15.0 torchvision==0.29.2
# Instala as dependências fixadas no pyproject; o código vem montado em /opt/limiar/src em runtime.
COPY pyproject.toml /build/pyproject.toml
COPY src /build/src
RUN /opt/limiar-venv/bin/pip install --no-cache-dir /build \
 && /opt/limiar-venv/bin/pip uninstall -y limiar \
 && rm -rf /build
COPY infra/airflow/limiar-py /usr/local/bin/limiar-py
RUN chmod 755 /usr/local/bin/limiar-py
USER airflow
