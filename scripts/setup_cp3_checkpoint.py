"""Download the official TimesFM 3 checkpoint and record its immutable revision."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "data/cache/huggingface"))

from huggingface_hub import HfApi, snapshot_download


def main():
    repo = "google/timesfm-3.0-pytorch"
    destination = ROOT / "data/models/timesfm3"
    revision = "43046b85ec22d584a13f8098c2ed39c889e129c2"
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    files = ["config.json", "model.safetensors", "LICENSE", "README.md"]
    snapshot_download(repo, revision=info.sha, local_dir=destination,
                      allow_patterns=files)
    checksums = {}
    for name in files:
        path = destination / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        checksums[name] = {"bytes": path.stat().st_size, "sha256": digest}
        sibling = next(s for s in info.siblings if s.rfilename == name)
        if sibling.lfs is not None:
            assert digest == sibling.lfs.sha256, f"Checksum mismatch: {name}"
    manifest = {"repo_id": repo, "revision": info.sha,
                "files": checksums, "download_verified": True}
    (destination / "download_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
