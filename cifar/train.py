"""Modeli eğitir, test eder ve arayüzün okuduğu dosyaları yazar.

    python -m cifar.train --epochs 30
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import tensorflow as tf

from . import data, evaluate, model as cnn
from .config import ARTIFACTS, METRICS_FILE, MODEL_FILE, SEED, TEST_FILE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="hızlı deneme için eğitim örneği sayısı")
    parser.add_argument("--out", type=Path, default=ARTIFACTS)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)

    (x, y), (x_val, y_val), (x_test, y_test) = data.load()
    if args.limit:
        x, y = x[: args.limit], y[: args.limit]

    train_ds = data.pipeline(x, y, args.batch_size, training=True)
    val_ds = data.pipeline(x_val, y_val, 256)

    net = cnn.build()
    steps = args.epochs * int(np.ceil(len(x) / args.batch_size))
    schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4, warmup_target=3e-3,
        warmup_steps=max(steps // 10, 1),
        decay_steps=max(steps - steps // 10, 1), alpha=0.01,
    )
    net.compile(
        optimizer=tf.keras.optimizers.AdamW(schedule, weight_decay=1e-2),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    started = time.time()
    history = net.fit(train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2)
    seconds = time.time() - started

    probabilities = net.predict(x_test.astype("float32"), batch_size=256, verbose=0)
    metrics = evaluate.report(probabilities, y_test)
    metrics["history"] = {
        key: [round(float(v), 5) for v in history.history[key]]
        for key in ("accuracy", "val_accuracy", "loss", "val_loss")
    }
    metrics["training"] = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "train_size": int(len(x)),
        "validation_size": int(len(x_val)),
        "minutes": round(seconds / 60, 1),
        "date": date.today().isoformat(),
    }
    metrics["parameters"] = int(net.count_params())

    net.save(args.out / MODEL_FILE)
    np.savez_compressed(args.out / TEST_FILE, images=x_test, labels=y_test)
    (args.out / METRICS_FILE).write_text(json.dumps(metrics, ensure_ascii=False))
    print(f"Test doğruluğu: {metrics['accuracy']:.4f}  ({seconds / 60:.1f} dk)")


if __name__ == "__main__":
    main()
