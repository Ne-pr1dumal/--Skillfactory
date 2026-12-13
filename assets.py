"""Загрузка демонстрационных данных из LILA BC и опубликованных весов из Zenodo."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

IMAGE_BASE = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images"
MODEL_NAME = "MDV6-yolov10-c.pt"
MODEL_URL = f"https://zenodo.org/records/15398270/files/{MODEL_NAME}"
MODEL_SHA256 = "21ee78a2d4887128e2a4920937d3295b493f44d788d13e1a635378c16dd74ef7"


def download(url, path, sha256=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and (sha256 is None or hashlib.sha256(path.read_bytes()).hexdigest() == sha256):
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with requests.get(url, stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            with partial.open("wb") as target:
                for chunk in response.iter_content(chunk_size=65536):
                    target.write(chunk)
        if sha256 and hashlib.sha256(partial.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"Контрольная сумма {path.name} отличается от ожидаемой.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def prepare_sample(rows):
    for row in rows:
        name = row["file"]
        download(f"{IMAGE_BASE}/{name}", Path("sample") / name)
    weights = Path("models") / MODEL_NAME
    download(MODEL_URL, weights, MODEL_SHA256)
    return weights
