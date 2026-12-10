"""Valida respostas da API contra contracts/api/openapi.yaml (spec 008, CA1).

O OpenAPI 3.1 usa JSON Schema 2020-12, então os schemas do próprio contrato validam as
respostas; os $ref internos são resolvidos por um registry do `referencing`.
"""

from functools import lru_cache
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

CONTRACT = Path(__file__).resolve().parents[1] / "contracts" / "api" / "openapi.yaml"
URI = "urn:limiar:openapi"


@lru_cache(maxsize=1)
def spec() -> dict:
    return yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def registry() -> Registry:
    return Registry().with_resource(URI, Resource.from_contents(spec(), default_specification=DRAFT202012))


def contract_routes() -> set[tuple[str, str]]:
    return {(p, m.upper()) for p, ops in spec()["paths"].items() for m in ops}


def _esc(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")  # JSON Pointer (RFC 6901)


def response_schema(path: str, method: str, status: int) -> tuple[str, str]:
    """Devolve (JSON Pointer do schema dentro do contrato, media type). Apontar para o schema
    pela posição no documento faz os $ref internos ("#/components/...") resolverem."""
    resp = spec()["paths"][path][method.lower()]["responses"][str(status)]
    base = f"/paths/{_esc(path)}/{method.lower()}/responses/{status}"
    if "$ref" in resp:
        name = resp["$ref"].rsplit("/", 1)[-1]
        resp, base = spec()["components"]["responses"][name], f"/components/responses/{name}"
    (media, _), = resp["content"].items()
    return f"{base}/content/{_esc(media)}/schema", media


def assert_conforms(response, path: str, method: str) -> None:
    pointer, media = response_schema(path, method, response.status_code)
    assert response.headers["content-type"].startswith(media), (response.headers["content-type"], media)
    schema = {"$ref": f"{URI}#{pointer}"}
    validator = Draft202012Validator(schema, registry=registry(), format_checker=Draft202012Validator.FORMAT_CHECKER)
    errors = sorted(validator.iter_errors(response.json()), key=lambda e: list(e.path))
    assert not errors, [f"{list(e.path)}: {e.message}" for e in errors[:3]]
