"""CIFAR-10 yükleme, doğrulama ayrımı ve veri artırma."""

import numpy as np
import tensorflow as tf

from .config import SEED, VALIDATION_SIZE


def load():
    """(eğitim, doğrulama, test) üçlülerini uint8 görüntülerle döndürür.

    Doğrulama kümesi eğitim verisinden ayrılır; test kümesi yalnızca
    en sondaki raporda kullanılır.
    """
    (x, y), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y, y_test = y.ravel().astype("int64"), y_test.ravel().astype("int64")

    order = np.random.default_rng(SEED).permutation(len(x))
    x, y = x[order], y[order]
    split = len(x) - VALIDATION_SIZE
    return (x[:split], y[:split]), (x[split:], y[split:]), (x_test, y_test)


def _augment(image, label):
    """Yatay çevirme, 4 piksel kaydırma ve 8x8 kesip çıkarma (cutout)."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.resize_with_crop_or_pad(image, 40, 40)
    image = tf.image.random_crop(image, (32, 32, 3))

    center = tf.random.uniform((2,), 0, 32, dtype=tf.int32)
    rows = tf.abs(tf.range(32) - center[0]) < 4
    cols = tf.abs(tf.range(32) - center[1]) < 4
    hole = tf.logical_and(rows[:, None], cols[None, :])
    image = tf.where(hole[:, :, None], tf.constant(128, image.dtype), image)
    return image, label


def pipeline(x, y, batch_size, training=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=SEED).map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
