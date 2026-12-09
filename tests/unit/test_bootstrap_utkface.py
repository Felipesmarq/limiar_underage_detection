import pytest

from bootstrap_fixtures import MALFORMED_UTK
from limiar.bootstrap.utkface import ParsedName, collect, parse_name


def test_valid_name():
    assert parse_name("25_0_2_20170116174525125.jpg.chip.jpg") == ParsedName(25, 0, 2, "25_0_2_20170116174525125")


@pytest.mark.parametrize("name", MALFORMED_UTK + ["foto.jpg", "25_0_2_x.jpg.chip.jpg"])
def test_malformed_names(name):
    assert parse_name(name) == "nome_invalido"


@pytest.mark.parametrize(
    "name,reason",
    [
        ("130_0_1_1.jpg.chip.jpg", "idade_fora_do_intervalo"),
        ("30_2_1_1.jpg.chip.jpg", "genero_invalido"),
        ("30_0_7_1.jpg.chip.jpg", "etnia_invalida"),
    ],
)
def test_out_of_range(name, reason):
    assert parse_name(name) == reason


def test_collect_counts_discards_and_duplicates(tmp_path):
    root = tmp_path / "raw" / "UTKFace"
    (root / "sub").mkdir(parents=True)
    for p in (root / "25_0_2_1.jpg.chip.jpg", root / "sub" / "25_0_2_1.jpg.chip.jpg", root / MALFORMED_UTK[0]):
        p.write_bytes(b"x")
    samples, discards = collect(root, tmp_path)
    assert [s.sample_id for s in samples] == ["utkface:25_0_2_1"]
    assert samples[0].file_path.startswith("raw/UTKFace/") and samples[0].face_detector == "precropped"
    assert discards == {"duplicado": 1, "nome_invalido": 1}
