"""Eğitilmiş model gerektirmez: geçici bir klasöre rastgele ağırlıklı model yazar."""

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import server
from cifar import evaluate, model as cnn
from cifar.config import METRICS_FILE, MODEL_FILE, TEST_FILE
from cifar.inference import prepare


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("artifacts")
    cnn.build().save(folder / MODEL_FILE)
    rng = np.random.default_rng(0)
    np.savez(folder / TEST_FILE,
             images=rng.integers(0, 256, (30, 32, 32, 3), dtype="uint8"),
             labels=np.arange(30) % 10)
    (folder / METRICS_FILE).write_text(json.dumps({"accuracy": 0.5}))
    original, server.ARTIFACT_DIR = server.ARTIFACT_DIR, folder
    yield TestClient(server.app)
    server.ARTIFACT_DIR = original


def encode(image, fmt="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


def test_prepare_crops_center_and_resizes():
    wide = Image.new("RGB", (300, 100), (255, 0, 0))
    wide.paste((0, 0, 255), (100, 0, 200, 100))
    pixels = prepare(encode(wide))
    assert pixels.shape == (32, 32, 3)
    assert pixels[16, 16].tolist() == [0, 0, 255]
    assert pixels[16, 0][2] > 200  # kırmızı kenarlar kırpıldı


def test_prepare_puts_transparency_on_white():
    assert prepare(encode(Image.new("RGBA", (40, 40), (0, 0, 0, 0))))[0, 0].tolist() == [255, 255, 255]


def test_upload_returns_probabilities_and_maps(client):
    body = encode(Image.new("RGB", (64, 64), (10, 120, 200)), "JPEG")
    result = client.post("/api/tahmin", files={"file": ("a.jpg", body)}).json()
    assert len(result["probabilities"]) == 10
    assert sum(result["probabilities"]) == pytest.approx(1, abs=1e-3)
    assert len(result["pixels"]) == 3072
    assert [block["size"] for block in result["blocks"]] == [32, 16, 8]


def test_upload_rejects_non_image(client):
    response = client.post("/api/tahmin", files={"file": ("a.txt", b"merhaba")})
    assert response.status_code == 400


def test_samples_cover_every_class_twice(client):
    labels = [item["label"] for item in client.get("/api/ornekler").json()]
    assert sorted(labels) == sorted(list(range(10)) * 2)


def test_unknown_sample_is_404(client):
    assert client.get("/api/tahmin/ornek/999").status_code == 404


def test_report_counts_confusions():
    probabilities = np.eye(10)[[0, 1, 1]]
    result = evaluate.report(probabilities, np.array([0, 1, 2]))
    assert result["confusion"][2][1] == 1
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["examples"]["2-1"][0][0] == 2
