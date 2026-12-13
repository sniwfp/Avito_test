"""Training and serialization for the candidate ranking models."""

from dataclasses import dataclass
from os import PathLike
from typing import Any, Iterator

import numpy as np


_KINDS = ("cat", "lgb", "yeti", "nn", "stable")
_THREADS = 6
_TREE_ITERATIONS = 120
_NN_EPOCHS = 4
_NN_BATCH_ROWS = 4096
_NN_BATCH_PAIRS = 1_048_576


def _check_kind(kind: str) -> None:
    if kind not in _KINDS:
        raise ValueError(f"Unknown model kind {kind!r}; expected one of {_KINDS}")


def _check_inputs(
    X: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float32, order="C")
    groups = np.asarray(groups)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("X must be a two-dimensional matrix with at least one feature")
    if groups.ndim != 1 or (
        groups.size
        and (not np.issubdtype(groups.dtype, np.integer) or np.any(groups <= 0))
    ):
        raise ValueError("groups must be a vector of positive integer lengths")
    groups = groups.astype(np.int64, copy=False)
    if groups.sum() != len(X):
        raise ValueError("Group lengths must sum to the number of rows in X")
    return X, groups


def _lightgbm() -> Any:
    try:
        import lightgbm
    except (ImportError, OSError) as exc:
        if "libomp" in str(exc).lower():
            raise RuntimeError(
                "LightGBM requires the OpenMP runtime (libomp). "
                "On macOS, install it with `brew install libomp`, then retry."
            ) from exc
        raise
    return lightgbm


def _catboost_model(kind: str, seed: int) -> Any:
    from catboost import CatBoostClassifier, CatBoostRanker

    params = dict(
        iterations=_TREE_ITERATIONS,
        depth=6,
        border_count=64,
        learning_rate=0.15,
        random_seed=seed,
        thread_count=_THREADS,
        allow_const_label=True,
        allow_writing_files=False,
        verbose=False,
    )
    if kind == "cat":
        return CatBoostClassifier(loss_function="Logloss", **params)
    return CatBoostRanker(loss_function="YetiRank", **params)


def train(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    kind: str,
    seed: int = 42,
) -> Any:
    """Fit on all rows. Group lengths describe consecutive requests in X."""
    _check_kind(kind)
    X, groups = _check_inputs(X, groups)
    y = np.asarray(y)
    if not len(X):
        raise ValueError("Training requires at least one row")
    if y.shape != (len(X),) or not np.all((y == 0) | (y == 1)):
        raise ValueError("y must contain one binary label per row")
    y = y.astype(np.uint8, copy=False)

    if kind in ("lgb", "stable"):
        lgb = _lightgbm()
        if kind == "stable":
            X = stable_features(X, groups)
        dataset = lgb.Dataset(X, label=y, group=groups)
        return lgb.train(
            {
                "objective": "lambdarank",
                "learning_rate": 0.10,
                "num_leaves": 31,
                "max_bin": 63,
                "num_threads": _THREADS,
                "deterministic": True,
                "force_col_wise": True,
                "seed": seed,
                "verbosity": -1,
            },
            dataset,
            num_boost_round=_TREE_ITERATIONS,
        )
    if kind == "nn":
        return _train_nn(X, y, groups, seed)

    model = _catboost_model(kind, seed)
    if kind == "yeti":
        group_ids = np.repeat(np.arange(len(groups), dtype=np.int64), groups)
        return model.fit(X, y, group_id=group_ids)
    return model.fit(X, y)


def predict(
    model: Any, X: np.ndarray, groups: np.ndarray, kind: str
) -> np.ndarray:
    """Return one raw score per row in the input order."""
    _check_kind(kind)
    X, groups = _check_inputs(X, groups)
    if not len(X):
        return np.empty(0, dtype=np.float32)
    if kind == "nn":
        return _predict_nn(model, X, groups)
    if kind in ("lgb", "stable"):
        if kind == "stable":
            X = stable_features(X, groups)
        scores = model.predict(X, raw_score=True, num_threads=_THREADS)
    elif kind == "yeti":
        scores = model.predict(X, thread_count=_THREADS)
    else:
        scores = model.predict(X, prediction_type="RawFormulaVal", thread_count=_THREADS)
    return np.asarray(scores).reshape(-1)


def save(model: Any, path: str | PathLike[str], kind: str) -> None:
    """Save a trained model to a single file."""
    _check_kind(kind)
    if kind != "nn":
        model.save_model(str(path))
        return

    import torch

    torch.save(
        {
            "weights": model.network.state_dict(),
            "mean": torch.from_numpy(model.mean),
            "scale": torch.from_numpy(model.scale),
        },
        path,
    )


def load(path: str | PathLike[str], kind: str) -> Any:
    """Restore a model saved by save."""
    _check_kind(kind)
    if kind in ("lgb", "stable"):
        return _lightgbm().Booster(model_file=str(path))
    if kind != "nn":
        model = _catboost_model(kind, seed=42)
        model.load_model(str(path))
        return model

    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        network = _make_network(data["mean"].numel())
    network.load_state_dict(data["weights"])
    return _AttentionModel(network.eval(), data["mean"].numpy(), data["scale"].numpy())


@dataclass
class _AttentionModel:
    network: Any
    mean: np.ndarray
    scale: np.ndarray


def _make_network(n_features: int) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class CandidateAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(nn.Linear(n_features, 24), nn.GELU())
            self.qkv = nn.Linear(24, 72)
            self.score = nn.Sequential(nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1))

        def forward(self, rows: Any, valid: Any) -> Any:
            embeddings = self.features(rows)
            query, key, value = self.qkv(embeddings).unsqueeze(1).chunk(3, dim=-1)
            context = F.scaled_dot_product_attention(
                query, key, value, attn_mask=valid[:, None, None, :]
            ).squeeze(1)
            return self.score(torch.cat((embeddings, context), dim=-1)).squeeze(-1)

    return CandidateAttention()


def _normalization(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = np.zeros(X.shape[1], dtype=np.int64)
    total = np.zeros(X.shape[1], dtype=np.float64)
    squares = np.zeros_like(total)
    for start in range(0, len(X), 8192):
        rows = X[start : start + 8192].astype(np.float64)
        valid = np.isfinite(rows)
        rows[~valid] = 0
        count += valid.sum(axis=0)
        total += rows.sum(axis=0)
        squares += (rows * rows).sum(axis=0)
    count = count.clip(min=1)
    mean = total / count
    scale = np.sqrt((squares / count - mean * mean).clip(min=0)).astype(np.float32)
    scale[scale == 0] = 1
    return mean.astype(np.float32), scale


def _group_batches(
    groups: np.ndarray, rng: np.random.Generator | None = None
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    starts = np.cumsum(groups) - groups
    # Put lengths 1, 2, 3–4, 5–8, etc. together to limit padding.
    buckets = np.ceil(np.log2(groups)).astype(np.int64)
    ordered = np.argsort(buckets, kind="stable")
    boundaries = np.flatnonzero(np.diff(buckets[ordered])) + 1
    batches = []
    for members in np.split(ordered, boundaries):
        if rng is not None:
            rng.shuffle(members)
        width = int(groups[members].max())
        batch_size = max(1, min(_NN_BATCH_ROWS // width, _NN_BATCH_PAIRS // width**2))
        batches.extend(
            members[i : i + batch_size] for i in range(0, len(members), batch_size)
        )
    if rng is not None:
        rng.shuffle(batches)
    for members in batches:
        lengths = groups[members, None]
        positions = np.arange(lengths.max())
        indices = starts[members, None] + np.minimum(positions, lengths - 1)
        yield indices, positions < lengths


def _nn_features(
    model: _AttentionModel, X: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    rows = X[indices]
    np.copyto(rows, model.mean, where=~np.isfinite(rows))
    rows -= model.mean
    rows /= model.scale
    return rows


def _train_nn(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int
) -> _AttentionModel:
    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(_THREADS)
    try:
        mean, scale = _normalization(X)
        rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = _AttentionModel(_make_network(X.shape[1]), mean, scale)
            optimizer = torch.optim.AdamW(model.network.parameters(), lr=0.003)
            for _ in range(_NN_EPOCHS):
                for indices, mask in _group_batches(groups, rng):
                    rows = torch.from_numpy(_nn_features(model, X, indices))
                    valid = torch.from_numpy(mask)
                    targets = torch.from_numpy(y[indices] * mask).float()
                    targets /= targets.sum(dim=-1, keepdim=True).clamp(min=1)
                    scores = model.network(rows, valid)
                    scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
                    loss = -(targets * scores.log_softmax(dim=-1)).sum(dim=-1).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
    finally:
        torch.set_num_threads(previous_threads)
    model.network.eval()
    return model


def _predict_nn(
    model: _AttentionModel, X: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    import torch

    if X.shape[1] != len(model.mean):
        raise ValueError(f"Expected {len(model.mean)} features, got {X.shape[1]}")
    scores = np.empty(len(X), dtype=np.float32)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(_THREADS)
    try:
        with torch.inference_mode():
            for indices, mask in _group_batches(groups):
                rows = torch.from_numpy(_nn_features(model, X, indices))
                batch = model.network(rows, torch.from_numpy(mask)).numpy()
                scores[indices[mask]] = batch[mask]
    finally:
        torch.set_num_threads(previous_threads)
    return scores


def stabilize(X: np.ndarray) -> np.ndarray:
    # Suppress the two strongest snapshot identifiers measured by the day classifier.
    X = X.copy()
    X[:, 33] = 0  # size of the historical catalog
    X[:, 37:39] = np.minimum(X[:, 37:39], 14 * 86400)
    return X


def stable_features(X: np.ndarray, groups: np.ndarray) -> np.ndarray:
    X = stabilize(X)
    offsets = groups.cumsum() - groups
    # Normalize graph and trend strength against alternatives in *this* request.
    signals = X[:, [11, 12, 14, 16, 35, 36, 45, 47]]
    peak = np.maximum.reduceat(signals, offsets, axis=0)
    relative = signals / np.maximum(np.repeat(peak, groups, axis=0), 1e-6)
    return np.ascontiguousarray(np.column_stack([X, relative]))
