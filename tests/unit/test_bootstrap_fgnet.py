import cv2
import numpy as np
import pytest

from bootstrap_fixtures import FakeDetector
from limiar.bootstrap.faces import Detection, square_crop
from limiar.bootstrap.fgnet import collect, parse_name


@pytest.mark.parametrize(
    "name,expected",
    [
        ("001A02.JPG", ("001", 2, "001A02")),
        ("001a43A.jpg", ("001", 43, "001A43a")),
        ("082A69.jpeg", ("082", 69, "082A69")),
    ],
)
def test_parse(name, expected):
    assert parse_name(name) == expected


def test_parse_invalid():
    assert parse_name("1A02.JPG") == "nome_invalido"
    assert parse_name("001A02.png") == "extensao_invalida"


def test_square_crop_geometry_and_margin():
    img = np.zeros((200, 300, 3), np.uint8)
    crop = square_crop(img, Detection(100, 50, 40, 60, 0.9))
    assert crop.shape[:2] == (90, 90)  # 60 × 1,5


def test_square_crop_replicates_border():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :10] = 200  # faixa clara na borda esquerda
    crop = square_crop(img, Detection(0, 30, 40, 40, 0.9))  # caixa encostada na borda
    assert crop.shape[:2] == (60, 60)
    assert (crop[:, 0] == 200).all()  # região fora da imagem replicou a borda


def test_collect_crops_and_counts(tmp_path):
    root = tmp_path / "raw" / "FGNET"
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    cv2.imwrite(str(root / "001A02.JPG"), rng.integers(1, 255, (80, 60, 3), dtype=np.uint8))
    cv2.imwrite(str(root / "002A30.JPG"), np.zeros((80, 60, 3), np.uint8))
    (root / "003A05.JPG").write_bytes(b"nao e imagem")
    samples, discards = collect(root, tmp_path, tmp_path / "processed" / "fgnet", FakeDetector())
    assert [s.sample_id for s in samples] == ["fgnet:001A02"]
    s = samples[0]
    assert (s.subject_id, s.age, s.face_detector, s.face_score) == ("001", 2, "yunet", 0.87)
    assert (tmp_path / s.file_path).is_file() and s.file_path == "processed/fgnet/001A02.jpg"
    assert cv2.imread(str(tmp_path / s.file_path)).shape[:2] == (48, 48)  # 32 × 1,5
    assert discards == {"sem_rosto": 1, "ilegivel": 1}
