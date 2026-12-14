"""Tek görüntü için tahmin ve ara katman çıktıları."""

import io

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from .model import BLOCK_OUTPUTS

MAPS_PER_BLOCK = 12


def prepare(raw: bytes) -> np.ndarray:
    """Yüklenen dosyayı ortadan kare kırpıp 32x32 RGB'ye indirir."""
    with Image.open(io.BytesIO(raw)) as image:
        image = ImageOps.exif_transpose(image)
        # Saydam alanlar siyaha dönmesin diye beyaz zemine oturtulur.
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            backdrop = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(backdrop, image)
        image = image.convert("RGB")
        image = ImageOps.fit(image, (32, 32), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype="uint8")


class Classifier:
    def __init__(self, model_path):
        model = tf.keras.models.load_model(model_path)
        self._probe = tf.keras.Model(
            model.inputs,
            [model.output] + [model.get_layer(name).output for name in BLOCK_OUTPUTS],
        )

    def run(self, pixels: np.ndarray) -> dict:
        batch = tf.constant(pixels[None].astype("float32"))
        probabilities, *blocks = self._probe(batch, training=False)
        return {
            "probabilities": [round(float(p), 5) for p in probabilities[0].numpy()],
            "blocks": [self._strongest_maps(b[0].numpy()) for b in blocks],
        }

    @staticmethod
    def _strongest_maps(activation: np.ndarray) -> dict:
        """En güçlü yanıt veren kanalları 0-255 aralığına ölçekler."""
        height, width, channels = activation.shape
        strongest = np.argsort(-activation.mean(axis=(0, 1)))[:MAPS_PER_BLOCK]
        maps = []
        for channel in strongest:
            plane = activation[:, :, channel]
            scaled = plane / max(float(plane.max()), 1e-6)
            maps.append({
                "channel": int(channel),
                "values": (scaled * 255).astype("uint8").ravel().tolist(),
            })
        return {"size": int(width), "channels": int(channels), "maps": maps}
