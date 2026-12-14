"""Tahmin API'si ve arayüz sunucusu.

    uvicorn app.server:app --port 8010
"""

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from cifar.config import ARTIFACTS, CLASSES, METRICS_FILE, MODEL_FILE, ROOT, TEST_FILE
from cifar.inference import Classifier, prepare

MAX_UPLOAD = 10 * 1024 * 1024
ARTIFACT_DIR = Path(os.environ.get("CIFAR_ARTIFACTS", ARTIFACTS))

app = FastAPI(title="CIFAR-10 sınıflandırma")


def _artifact(name: str) -> Path:
    path = ARTIFACT_DIR / name
    if not path.exists():
        raise HTTPException(503, "Model henüz eğitilmedi. Önce: python -m cifar.train")
    return path


# Önbellek dosyanın değişme zamanına bağlı: yeniden eğitim sonrası sunucu
# kapatılmadan yeni model okunur.
def _fresh(loader, name):
    path = _artifact(name)
    return loader(path, path.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _load_classifier(path, _version):
    return Classifier(path)


@lru_cache(maxsize=1)
def _load_test_set(path, _version):
    with np.load(path) as data:
        return data["images"], data["labels"]


def _test_image(index: int):
    images, labels = _fresh(_load_test_set, TEST_FILE)
    if not 0 <= index < len(images):
        raise HTTPException(404, "Bu numarada test görüntüsü yok.")
    return images[index], int(labels[index])


def _predict(pixels: np.ndarray) -> dict:
    result = _fresh(_load_classifier, MODEL_FILE).run(pixels)
    result["pixels"] = pixels.ravel().tolist()
    return result


@app.get("/api/siniflar")
def classes():
    return CLASSES


@app.get("/api/metrikler")
def metrics():
    return json.loads(_artifact(METRICS_FILE).read_text())


@app.get("/api/ornekler")
def samples(seed: int = 0):
    """Her sınıftan iki test görüntüsü, karışık sırada."""
    _, labels = _fresh(_load_test_set, TEST_FILE)
    rng = np.random.default_rng(seed)
    picked = np.concatenate(
        [rng.choice(np.flatnonzero(labels == c), 2, replace=False) for c in range(10)]
    )
    rng.shuffle(picked)
    return [{"id": int(i), "label": int(labels[i])} for i in picked]


@app.get("/api/gorsel/{index}.png")
def image(index: int):
    pixels, _ = _test_image(index)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return Response(buffer.getvalue(), media_type="image/png")


@app.get("/api/tahmin/ornek/{index}")
def predict_sample(index: int):
    pixels, label = _test_image(index)
    return _predict(pixels) | {"label": label}


@app.post("/api/tahmin")
def predict_upload(file: UploadFile):
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Dosya 10 MB sınırını aşıyor. Daha küçük bir görsel seç.")
    try:
        pixels = prepare(raw)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Dosya okunamadı. PNG, JPEG ya da WebP bir görsel yükle.")
    return _predict(pixels)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
