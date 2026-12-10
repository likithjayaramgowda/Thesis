"""Download the six ONNX files and check their SHA-256.

Usage (from the repository root):  python -m api.fetch_models <base-url> <folder>
"""
import sys
import urllib.request
from pathlib import Path

from api.models import MODELS, find_model


def main(base_url, folder):
    for dataset, tasks in MODELS.items():
        for task, (name, _) in tasks.items():
            target = Path(folder) / dataset / name
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{base_url.rstrip('/')}/{dataset}/{name}", target)
            find_model(folder, dataset, task)
            print(f"verified {target}")


if __name__ == "__main__":
    main(*sys.argv[1:])
