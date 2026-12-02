-- Executado pelo entrypoint do container postgres (docker-entrypoint-initdb.d), em ordem alfabética.
-- O banco da aplicação ("limiar") é criado pela variável POSTGRES_DB do compose.
-- Airflow e MLflow ficam em bancos separados na mesma instância (ADR 0003).

CREATE DATABASE airflow;
CREATE DATABASE mlflow;
