from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

MODEL_FILE = "model.keras"
METRICS_FILE = "metrics.json"
TEST_FILE = "test_set.npz"

# CIFAR-10 etiket sırasıyla aynı.
CLASSES = [
    "Uçak", "Otomobil", "Kuş", "Kedi", "Geyik",
    "Köpek", "Kurbağa", "At", "Gemi", "Kamyon",
]

SEED = 42
VALIDATION_SIZE = 5000
