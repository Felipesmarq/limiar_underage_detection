-- =====================================================================
-- Limiar — schema do banco da aplicação (PostgreSQL 16), contrato v1
-- Schemas:
--   raw  -> o que chega do MQTT, como chegou (após validação)
--   ml   -> dataset de bootstrap, embeddings, predições e métricas
-- Regra de privacidade (constituição, Art. 2): nenhuma tabela guarda imagem.
-- Aplicado pelo db-migrate numa transação (ADR 0010): este arquivo não tem BEGIN/COMMIT.
-- =====================================================================

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS ml;

-- ---------------------------------------------------------------------
-- raw: dispositivos e eventos vindos do edge
-- ---------------------------------------------------------------------

-- O ingestor faz upsert do device em TODA mensagem (status ou embedding),
-- porque um embedding pode chegar antes do primeiro status e as FKs abaixo exigem o device.
CREATE TABLE raw.device (
    device_id        TEXT PRIMARY KEY CHECK (device_id ~ '^totem-[a-z0-9-]{1,40}$'),
    site_label       TEXT,
    first_seen_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_status      TEXT CHECK (last_status IN ('online', 'offline')),
    last_status_at   TIMESTAMPTZ
);

CREATE TABLE raw.device_status (
    status_id         BIGSERIAL PRIMARY KEY,
    device_id         TEXT NOT NULL REFERENCES raw.device (device_id),
    status            TEXT NOT NULL CHECK (status IN ('online', 'offline')),
    sent_at           TIMESTAMPTZ NOT NULL,
    received_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    uptime_s          DOUBLE PRECISION CHECK (uptime_s >= 0),
    events_published  INTEGER CHECK (events_published >= 0),
    events_dropped    INTEGER CHECK (events_dropped >= 0),
    target_fps        REAL CHECK (target_fps > 0),
    -- O status é retained: o broker o reentrega a cada reconexão do ingestor.
    -- O ingestor grava com ON CONFLICT DO NOTHING para não duplicar.
    CONSTRAINT uq_device_status_msg UNIQUE (device_id, sent_at, status)
);
CREATE INDEX ix_device_status_device_time ON raw.device_status (device_id, received_at DESC);

CREATE TABLE raw.embedding_event (
    event_id                 UUID PRIMARY KEY,               -- idempotência (QoS 1 pode reentregar)
    device_id                TEXT NOT NULL REFERENCES raw.device (device_id),
    schema_version           TEXT NOT NULL,
    captured_at              TIMESTAMPTZ NOT NULL,
    published_at             TIMESTAMPTZ NOT NULL,
    received_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    backbone                 TEXT NOT NULL CHECK (backbone IN ('farl-vit-b16', 'clip-vit-b16')),
    backbone_weights_sha256  CHAR(64) NOT NULL,
    embedding_dim            SMALLINT NOT NULL CHECK (embedding_dim BETWEEN 1 AND 4096),
    embedding                REAL[] NOT NULL,
    face_detector            TEXT NOT NULL CHECK (face_detector IN ('yunet', 'precropped')),
    face_score               REAL NOT NULL CHECK (face_score BETWEEN 0 AND 1),
    face_bbox_norm           REAL[] NOT NULL,
    detect_ms                REAL CHECK (detect_ms >= 0),
    embed_ms                 REAL CHECK (embed_ms >= 0),
    -- Só na simulação: idade real, para monitorar recall ao vivo.
    label_age                SMALLINT CHECK (label_age BETWEEN 0 AND 120),
    label_source             TEXT CHECK (label_source IN ('utkface', 'fgnet')),
    label_sample_id          TEXT,
    CONSTRAINT ck_embedding_len CHECK (cardinality(embedding) = embedding_dim),
    CONSTRAINT ck_bbox_len      CHECK (cardinality(face_bbox_norm) = 4),
    CONSTRAINT ck_label_all_or_none CHECK (
        (label_age IS NULL AND label_source IS NULL AND label_sample_id IS NULL)
        OR (label_age IS NOT NULL AND label_source IS NOT NULL AND label_sample_id IS NOT NULL)
    )
);
CREATE INDEX ix_event_received ON raw.embedding_event (received_at DESC);
CREATE INDEX ix_event_device_received ON raw.embedding_event (device_id, received_at DESC);
-- A DAG batch_inference busca pendentes do backbone e dos pesos do champion (ADR 0009).
CREATE INDEX ix_event_backbone_received ON raw.embedding_event (backbone, backbone_weights_sha256, received_at);

CREATE TABLE raw.rejected_message (
    rejected_id   BIGSERIAL PRIMARY KEY,
    topic         TEXT NOT NULL,
    received_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    reason        TEXT NOT NULL,            -- ex.: 'schema', 'device_id_mismatch', 'embedding_len', 'not_normalized'
    detail        TEXT,
    payload_bytes INTEGER NOT NULL,
    payload_head  TEXT                      -- primeiros 2 KB do payload, para depuração
);
CREATE INDEX ix_rejected_received ON raw.rejected_message (received_at DESC);

-- ---------------------------------------------------------------------
-- ml: dataset de bootstrap e embeddings extraídos (offline)
-- ---------------------------------------------------------------------

CREATE TABLE ml.bootstrap_sample (
    sample_id     TEXT PRIMARY KEY,                     -- ex.: 'utkface:25_0_2_20170116174525125'
    dataset       TEXT NOT NULL CHECK (dataset IN ('utkface', 'fgnet', 'clap2016')),
    subject_id    TEXT,                                 -- obrigatório no FG-NET (Leave-One-Person-Out)
    age           SMALLINT NOT NULL CHECK (age BETWEEN 0 AND 120),
    gender        SMALLINT CHECK (gender IN (0, 1)),    -- rótulo do dataset, usado só na análise de viés
    race          SMALLINT CHECK (race BETWEEN 0 AND 4),
    split         TEXT NOT NULL CHECK (split IN ('train', 'val', 'test', 'stream', 'external_test')),
    fold          SMALLINT CHECK (fold BETWEEN 0 AND 9), -- fold do k-fold, só para split = 'train'
    file_path     TEXT NOT NULL,                        -- caminho relativo dentro do volume data/ (imagem nunca vai ao banco)
    face_detector TEXT NOT NULL CHECK (face_detector IN ('yunet', 'precropped')),
    face_score    REAL CHECK (face_score BETWEEN 0 AND 1),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ck_fgnet_subject CHECK (dataset <> 'fgnet' OR subject_id IS NOT NULL),
    CONSTRAINT ck_fold_only_train CHECK (fold IS NULL OR split = 'train')
);
CREATE INDEX ix_sample_dataset_split ON ml.bootstrap_sample (dataset, split);

CREATE TABLE ml.bootstrap_embedding (
    sample_id        TEXT NOT NULL REFERENCES ml.bootstrap_sample (sample_id) ON DELETE CASCADE,
    backbone         TEXT NOT NULL CHECK (backbone IN ('farl-vit-b16', 'clip-vit-b16')),
    weights_sha256   CHAR(64) NOT NULL,
    embedding_dim    SMALLINT NOT NULL,
    embedding        REAL[] NOT NULL,
    extracted_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (sample_id, backbone),
    CONSTRAINT ck_boot_embedding_len CHECK (cardinality(embedding) = embedding_dim)
);

-- ---------------------------------------------------------------------
-- ml: inferência online (micro-lotes do Airflow)
-- ---------------------------------------------------------------------

CREATE TABLE ml.inference_batch (
    batch_id     UUID PRIMARY KEY,
    dag_run_id   TEXT NOT NULL,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at  TIMESTAMPTZ,
    n_events     INTEGER NOT NULL DEFAULT 0 CHECK (n_events >= 0),
    status       TEXT NOT NULL CHECK (status IN ('running', 'success', 'failed')),
    error        TEXT
);

CREATE TABLE ml.prediction (
    prediction_id   BIGSERIAL PRIMARY KEY,
    event_id        UUID NOT NULL REFERENCES raw.embedding_event (event_id),
    batch_id        UUID REFERENCES ml.inference_batch (batch_id),
    model_name      TEXT NOT NULL,           -- nome no Model Registry do MLflow
    model_version   TEXT NOT NULL,
    model_run_id    TEXT NOT NULL,           -- run_id do MLflow (rastreabilidade, Art. 6)
    predicted_age   REAL NOT NULL,
    predicted_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    latency_ms      REAL CHECK (latency_ms >= 0),  -- received_at do evento -> predicted_at
    CONSTRAINT uq_prediction_event_model UNIQUE (event_id, model_name, model_version)
);
CREATE INDEX ix_prediction_time ON ml.prediction (predicted_at DESC);

-- Uma linha por cabeça de menoridade (12, 13, 15, 16, 18, 21).
-- Um modelo sem as cabeças da contribuição a) simplesmente não gera linhas para 13 e 16.
CREATE TABLE ml.prediction_head (
    prediction_id       BIGINT NOT NULL REFERENCES ml.prediction (prediction_id) ON DELETE CASCADE,
    threshold_age       SMALLINT NOT NULL CHECK (threshold_age IN (12, 13, 15, 16, 18, 21)),
    probability         REAL NOT NULL CHECK (probability BETWEEN 0 AND 1),   -- P(idade < threshold_age)
    operating_threshold REAL NOT NULL CHECK (operating_threshold BETWEEN 0 AND 1), -- escolhido na validação (recall 0,99)
    is_minor            BOOLEAN NOT NULL,
    PRIMARY KEY (prediction_id, threshold_age),
    -- A comparação aqui é em REAL (float32). Quem grava deve arredondar probability e
    -- operating_threshold para float32 ANTES de calcular is_minor; senão um valor a ~1e-8
    -- do limiar pode violar a constraint e derrubar o lote.
    CONSTRAINT ck_is_minor_consistent CHECK (is_minor = (probability >= operating_threshold))
);

-- Eventos que a API rejeitou individualmente (422 com invalid_items, ver openapi.yaml).
-- Tirá-los da fila evita que um único evento ruim faça todo lote seguinte falhar (ADR 0009).
-- Falhas transitórias (503, timeout, banco fora) NÃO entram aqui: o evento continua pendente.
CREATE TABLE ml.prediction_failure (
    event_id       UUID NOT NULL REFERENCES raw.embedding_event (event_id),
    batch_id       UUID NOT NULL REFERENCES ml.inference_batch (batch_id),
    model_name     TEXT NOT NULL,
    model_version  TEXT NOT NULL,
    reason         TEXT NOT NULL,            -- ex.: 'embedding_len', 'not_normalized'
    detail         TEXT,
    failed_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, model_name, model_version)
);
CREATE INDEX ix_prediction_failure_time ON ml.prediction_failure (failed_at DESC);

-- ---------------------------------------------------------------------
-- Views usadas pelo Airflow, pela API e pelo dashboard
-- ---------------------------------------------------------------------

-- Eventos ainda sem predição e sem falha registrada (consumidos pela DAG batch_inference).
-- A view NÃO sabe qual é o champion. A DAG sempre filtra pelo backbone e pelos pesos dele:
--   SELECT ... FROM ml.v_pending_event
--   WHERE backbone = %(backbone)s AND backbone_weights_sha256 = %(weights_sha256)s
--   ORDER BY received_at LIMIT 256;
-- Eventos de outro backbone ficam pendentes e aparecem no dashboard como "sem modelo compatível".
CREATE VIEW ml.v_pending_event AS
SELECT e.*
FROM raw.embedding_event e
WHERE NOT EXISTS (SELECT 1 FROM ml.prediction p WHERE p.event_id = e.event_id)
  AND NOT EXISTS (SELECT 1 FROM ml.prediction_failure f WHERE f.event_id = e.event_id);

-- Resultado de cada cabeça para eventos rotulados (simulação).
-- A API agrega por janela de tempo para calcular recall, taxa de falso adulto e F2 ao vivo.
CREATE VIEW ml.v_labeled_head_outcome AS
SELECT
    p.prediction_id,
    e.event_id,
    e.device_id,
    e.received_at,
    p.predicted_at,
    p.model_name,
    p.model_version,
    h.threshold_age,
    e.label_age,
    (e.label_age < h.threshold_age) AS is_minor_true,
    h.is_minor                      AS is_minor_pred,
    CASE
        WHEN e.label_age <  h.threshold_age AND h.is_minor     THEN 'TP'
        WHEN e.label_age <  h.threshold_age AND NOT h.is_minor THEN 'FN'  -- falso adulto
        WHEN e.label_age >= h.threshold_age AND h.is_minor     THEN 'FP'
        ELSE 'TN'
    END AS outcome,
    abs(p.predicted_age - e.label_age) AS abs_age_error
FROM ml.prediction p
JOIN raw.embedding_event e ON e.event_id = p.event_id
JOIN ml.prediction_head h  ON h.prediction_id = p.prediction_id
WHERE e.label_age IS NOT NULL;
