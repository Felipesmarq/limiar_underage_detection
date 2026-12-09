import shutil
import socket
import subprocess
import time
import uuid
from pathlib import Path

import pytest

from limiar.data.synthetic import make_synthetic

REPO = Path(__file__).resolve().parents[1]
PG_IMAGE = "postgres:16.16-alpine"  # a mesma do docker-compose.yml


@pytest.fixture(scope="session")
def small_data():
    return make_synthetic(n=1500, seed=7, n_external=150)


@pytest.fixture(scope="session")
def data():
    return make_synthetic(n=6000, seed=0, n_external=1000)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def pg_url():
    """Postgres descartável com o contrato do banco aplicado (00 + 01). Marca: db.

    Sobe um container próprio (nome aleatório, porta livre em 127.0.0.1) e o remove ao
    final; nunca toca no Postgres do compose de desenvolvimento.
    """
    if shutil.which("docker") is None:
        pytest.skip("Docker indisponível")
    name = f"limiar-test-{uuid.uuid4().hex[:8]}"
    port = _free_port()
    subprocess.run(
        [
            "docker", "run", "-d", "--rm", "--name", name,
            "-e", "POSTGRES_USER=limiar", "-e", "POSTGRES_PASSWORD=test", "-e", "POSTGRES_DB=limiar",
            "-p", f"127.0.0.1:{port}:5432",
            "-v", f"{REPO / 'contracts/db/00_databases.sql'}:/docker-entrypoint-initdb.d/00_databases.sql:ro",
            "-v", f"{REPO / 'contracts/db'}:/migrations:ro",
            PG_IMAGE,
        ],
        check=True, capture_output=True,
    )
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            ok = subprocess.run(
                ["docker", "exec", name, "pg_isready", "-q", "-h", "127.0.0.1", "-U", "limiar", "-d", "limiar"],
                capture_output=True,
            )
            if ok.returncode == 0:
                break
            time.sleep(0.5)
        else:
            pytest.fail("Postgres de teste não ficou pronto")
        for sql in sorted((REPO / "contracts/db").glob("[0-9][0-9]_*.sql")):
            if sql.name == "00_databases.sql":
                continue
            subprocess.run(
                ["docker", "exec", name, "psql", "-q", "-v", "ON_ERROR_STOP=1", "-U", "limiar",
                 "-d", "limiar", "-1", "-f", f"/migrations/{sql.name}"],
                check=True, capture_output=True,
            )
        yield f"postgresql://limiar:test@127.0.0.1:{port}/limiar"
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)


@pytest.fixture()
def clean_db(pg_url):
    """Esvazia as tabelas de ml.* e raw.* antes do teste."""
    import psycopg

    with psycopg.connect(pg_url) as conn:
        conn.execute(
            "TRUNCATE ml.bootstrap_embedding, ml.bootstrap_sample, ml.prediction_head, ml.prediction,"
            " ml.prediction_failure, ml.inference_batch, raw.embedding_event, raw.device_status,"
            " raw.rejected_message, raw.device CASCADE"
        )
    return pg_url


MQTT_IMAGE = "eclipse-mosquitto:2.1.4-alpine"  # a mesma do docker-compose.yml


@pytest.fixture()
def mqtt_broker(tmp_path):
    """Mosquitto descartável com persistência e acesso anônimo, numa porta livre. Marca: db.

    Devolve (host, porta).
    """
    if shutil.which("docker") is None:
        pytest.skip("Docker indisponível")
    conf = tmp_path / "mosquitto.conf"
    conf.write_text("listener 1883\nallow_anonymous true\npersistence true\npersistence_location /mosquitto/data/\n")
    name = f"limiar-test-mqtt-{uuid.uuid4().hex[:8]}"
    port = _free_port()
    subprocess.run(
        ["docker", "run", "-d", "--rm", "--name", name, "-p", f"127.0.0.1:{port}:1883",
         "-v", f"{conf}:/mosquitto/config/mosquitto.conf:ro", MQTT_IMAGE],
        check=True, capture_output=True,
    )

    def wait_ready():
        deadline = time.time() + 30
        while time.time() < deadline:
            ok = subprocess.run(["docker", "exec", name, "mosquitto_sub", "-h", "localhost",
                                 "-t", "$SYS/broker/uptime", "-C", "1", "-W", "2"], capture_output=True)
            if ok.returncode == 0:
                return
            time.sleep(0.3)
        pytest.fail("Mosquitto de teste não ficou pronto")

    try:
        wait_ready()
        yield "127.0.0.1", port
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
