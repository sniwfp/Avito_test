"""Build or reuse the Avito temporal candidate cache, checked against input hashes."""

import hashlib
import json
from pathlib import Path

from avito_i2i import build, dataset, prepare
import cold_labels

FILES = ("catalog.parquet", "history.parquet", "requests.parquet", "requests_extra.parquet")
TRAIN_DAYS = tuple(range(5, 15))
DEV_DAYS = (4, 3)
REPORT_DAY = 2


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def attach(source, target):
    source = source.resolve()
    if target.exists():
        if target.resolve() != source:
            raise ValueError(f"{target} already exists with a different source")
    else:
        target.symlink_to(source, target_is_directory=True)


def available(day, pool):
    try:
        dataset.metadata(day, pool)
    except (OSError, ValueError, KeyError):
        return False
    root = Path("artifacts") / f"pool{pool}"
    return all((root / f"{day}-{i}.bin").is_file() for i in range(64))


def prepare_cache(data, cache=None, workers=3):
    data = Path(data).resolve()
    if not all((data / file).is_file() for file in FILES):
        raise FileNotFoundError("Expected four original Parquet files in DATA_DIR")
    Path("data").mkdir(exist_ok=True)
    attach(data, Path("data/raw"))
    root = Path("artifacts")
    root.mkdir(exist_ok=True)
    packed = root / "packed"
    if cache:
        cache = Path(cache)
        manifest = json.loads((cache / "packed/manifest.json").read_text())
        for file in FILES:
            if manifest.get(file) != sha(data / file):
                raise ValueError(f"Cache input does not match {file}")
        for name in ("packed", "pool100", "pool500"):
            source = cache / name
            if source.is_dir():
                attach(source, root / name)
    if not (packed / "manifest.json").exists():
        prepare.pack(data, packed)
    manifest = json.loads((packed / "manifest.json").read_text())
    if not cache and any(sha(data / file) != manifest.get(file) for file in FILES):
        raise ValueError("Prepared input changed. Use a fresh workspace.")
    if not all((packed / f"g{i}.bin").is_file() for i in range(64)):
        raise ValueError("Incomplete packed shards")
    evaluation_days = (*DEV_DAYS, REPORT_DAY)
    missing = [d for d in (*evaluation_days, *TRAIN_DAYS)
               if not (available(d, 100) or (d in evaluation_days and available(d, 500)))]
    if missing:
        if (root / "pool100").is_symlink():
            raise ValueError("Mounted cache lacks required folds. Clear CACHE_DIR and use a fresh workspace.")
        build.build(min(missing), max(missing), 100, workers)
    for day in evaluation_days:
        # Recompute labels from the original event log. They never enter sequence features.
        cold_labels.labels(day)


def day_batch(day, only_hits=False):
    choices = (100, 500) if day in (*DEV_DAYS, REPORT_DAY) else (100,)
    pool = next((p for p in choices if available(day, p)), None)
    if pool is None:
        raise ValueError(f"No validated candidate cache for day {-day}")
    meta = dataset.metadata(day, pool)
    path = Path("artifacts") / f"pool{pool}"
    groups = (pair for shard in range(64)
              for pair in dataset.records(path / f"{day}-{shard}.bin", 100))
    result = dataset.combine(groups, only_hits)
    if not only_hits and (len(result.header), int(result.header[:, 3].sum())) != (meta["positive"], meta["relevant"]):
        raise ValueError(f"Incomplete candidate coverage on day {-day}")
    return result
