"""Upload hf/ to one Hugging Face model repository, <user>/defect-inspection-models.

    python scripts/build_hf_cards.py               # writes hf/
    hf auth login                                  # once
    python scripts/publish_hf.py --dry-run
    python scripts/publish_hf.py

Needs:  pip install huggingface_hub
The repository is created public, because the demo downloads the files from the browser
without a token. Only the files listed below are uploaded.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "hf"
CONFIG_TS = ROOT / "demo" / "src" / "config.ts"
REPO_NAME = "defect-inspection-models"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_files():
    """repository path -> sha256, from the file names and hashes pinned in demo/src/config.ts."""
    text = CONFIG_TS.read_text(encoding="utf-8")
    pinned = re.findall(r"file: '(([^'_]+)_[^']+\.onnx)', bytes: \d+, sha256: '([0-9a-f]{64})'", text)
    if len(pinned) != 6:
        sys.exit(f"expected 6 pinned models in {CONFIG_TS}, found {len(pinned)}")
    return {f"{dataset}/{name}": digest for name, dataset, digest in pinned}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", help="user or organisation on the Hub (default: the logged-in user)")
    ap.add_argument("--dry-run", action="store_true", help="check the files and print what would be uploaded")
    args = ap.parse_args()

    if not (HF_DIR / "README.md").is_file():
        sys.exit("hf/README.md is missing; run scripts/build_hf_cards.py")
    expected = expected_files()
    for path, digest in expected.items():
        if not (HF_DIR / path).is_file() or sha256(HF_DIR / path) != digest:
            sys.exit(f"hf/{path} is missing or does not match the SHA-256 pinned in demo/src/config.ts")
    files = ["README.md", *sorted(expected)]

    api = HfApi()
    repo_id = f"{args.namespace or api.whoami()['name']}/{REPO_NAME}"
    print(f"Target: https://huggingface.co/{repo_id}")
    for path in files:
        print(f"  {(HF_DIR / path).stat().st_size:>10}  {path}")
    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=str(HF_DIR),
                      allow_patterns=files, commit_message="Upload ONNX models and model card")
    print(f"Uploaded. Build the demo with:\n  VITE_MODEL_BASE_URL=https://huggingface.co/{repo_id}/resolve/main npm run build")


if __name__ == "__main__":
    main()
