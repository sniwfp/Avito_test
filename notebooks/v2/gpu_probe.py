"""GPU CatBoost experiments on the known and expanded temporal labels.

Fit on days -14 through -5, select on -4, -3 and -2. There is no Stepik
inference or submission in this program.
"""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from avito_i2i import dataset, metrics
from ranking_probe import transform

ARTIFACTS = Path("artifacts")
DEV_DAYS = (4, 3, 2)


def expand_labels(batch, day):
    labels = pl.read_parquet(ARTIFACTS / f"extended{day}.parquet")
    query_keys = pl.DataFrame(
        {"user_id": batch.header[:, 0], "anchor": batch.header[:, 1]}
    )
    joined = query_keys.join(labels, on=["user_id", "anchor"], how="left", maintain_order="left")
    if not np.array_equal(joined["known"].to_numpy(), batch.header[:, 3]):
        raise ValueError(f"Known and expanded labels disagree on day {day}")
    return joined["extended"].to_numpy(), len(labels)


def summarize(batch, scores, expanded, count):
    known = metrics.evaluate(batch.y, scores, batch.groups, batch.header[:, 3])
    full = metrics.evaluate(batch.y, scores, batch.groups, expanded)
    return {
        "known_ndcg10": float(known["ndcg10"].mean()),
        "expanded_ndcg10": float(full["ndcg10"].sum() / count),
        "expanded_recall100": float(full["recall100"].sum() / count),
    }


def trim_groups(matrix, labels, groups, limit):
    n = int(groups[:limit].sum())
    return matrix[:n], labels[:n], groups[:limit]


def fit_gpu(iterations, task_type, smoke=False):
    x, y, groups = dataset.training(list(range(5, 15)), 4)
    if smoke:
        x, y, groups = trim_groups(x, y, groups, 256)
    stages = sorted({min(iterations, n) for n in (200, 400, 800, 1200, iterations)})
    settings = {
        "iterations": iterations, "depth": 8, "learning_rate": 0.055,
        "task_type": task_type, "thread_count": 6, "random_seed": 42,
        "verbose": 100, "allow_writing_files": False, "border_count": 64,
    }
    trials = (
        ("logloss", CatBoostClassifier, {"loss_function": "Logloss"}),
        ("yeti", CatBoostRanker, {"loss_function": "YetiRank"}),
    )
    report = {}
    for relative in (False, True):
        features = transform(x, groups) if relative else x
        for name, cls, args in trials:
            key = f"{name}{'_relative' if relative else ''}"
            model = cls(**settings, **args)
            start = perf_counter()
            fit_args = {}
            if cls is CatBoostRanker:
                fit_args["group_id"] = np.repeat(np.arange(len(groups)), groups)
            model.fit(features, y, **fit_args)
            if not smoke:
                model.save_model(str(ARTIFACTS / f"catboost-{key}.cbm"))
            results = []
            for day in DEV_DAYS:
                batch = dataset.day_batch(day, 100)
                expanded, count = expand_labels(batch, day)
                xf = transform(batch.X, batch.groups) if relative else batch.X
                if smoke:
                    limit = 128
                    batch = dataset.Batch(batch.header[:limit], *trim_groups(batch.X, batch.y, batch.groups, limit)[:2], batch.ids[:batch.groups[:limit].sum()])
                    expanded = expanded[:limit]
                    count = limit
                    xf = xf[:len(batch.y)]
                pool = Pool(xf)
                for end in stages:
                    predict_kwargs = {"prediction_type": "RawFormulaVal"} if cls is CatBoostClassifier else {}
                    scores = model.predict(pool, ntree_end=end, **predict_kwargs)
                    values = summarize(batch, scores, expanded, count)
                    row = {"day": -day, "rounds": end, **values}
                    print(key, row, flush=True)
                    results.append(row)
                del pool, xf, batch
            report[key] = {"seconds": perf_counter() - start, "scores": results}
            del model, fit_args
            gc.collect()
            if not smoke:
                (ARTIFACTS / "catboost-gpu-report.json").write_text(json.dumps(report, indent=2))
        del features


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1200)
    parser.add_argument("--device", choices=("GPU", "CPU"), default="GPU")
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    if options.iterations < 1:
        parser.error("--iterations must be positive")
    fit_gpu(options.iterations, options.device, options.smoke)
