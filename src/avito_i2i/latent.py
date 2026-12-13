"""Пилот ALS и Item2Vec на первых шардах четвёртого дня."""

import argparse
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .metrics import bootstrap, evaluate


_DAY = 4
_SECONDS = 86400
_CUTOFF = -_DAY * _SECONDS
_LOOKBACK = 10 * _SECONDS
_TOP = 100
_DIM = 12
_WEIGHT = 0.35
_HEADER = struct.Struct("<5i")
_CANDIDATE = np.dtype([("item", "<i4"), ("label", "<i4"), ("features", "<f4", 60)])


@dataclass
class Request:
    user: int
    anchor: int
    relevant: int
    items: np.ndarray
    labels: np.ndarray
    rrf: np.ndarray


def read_requests(path: Path) -> list[Request]:
    requests = []
    with path.open("rb") as stream:
        file_size = path.stat().st_size
        while header := stream.read(_HEADER.size):
            if len(header) != _HEADER.size:
                raise ValueError(f"Truncated request header in {path}")
            user, anchor, _, relevant, size = _HEADER.unpack(header)
            if relevant < 0 or size < 0:
                raise ValueError(f"Invalid request counts in {path}")
            if stream.tell() + size * _CANDIDATE.itemsize > file_size:
                raise ValueError(f"Truncated candidate rows in {path}")
            count = min(_TOP, size)
            rows = np.frombuffer(stream.read(count * _CANDIDATE.itemsize), dtype=_CANDIDATE)
            stream.seek((size - count) * _CANDIDATE.itemsize, 1)
            requests.append(
                Request(user, anchor, relevant, rows["item"], rows["label"], rows["features"][:, 0])
            )
    return requests


def read_prefix(path: Path) -> np.ndarray:
    """Read only events visible in the historical day-4 snapshot."""
    if not path.stat().st_size:
        return np.empty((0, 9), dtype=np.int32)
    rows = np.memmap(path, dtype="<i4", mode="r").reshape(-1, 9)
    times, kinds, first, last = rows[:, 5:9].T
    visible = (
        (times >= _CUTOFF - _LOOKBACK)
        & (times < _CUTOFF)
        & (kinds >= 0)
        & (first <= _DAY)
        & (last >= _DAY)
    )
    return rows[visible]


def _als_update(confidence: csr_matrix, fixed: np.ndarray, factors: np.ndarray) -> None:
    gram = fixed.T @ fixed + np.eye(_DIM, dtype=np.float32) * 0.15
    for start in range(0, len(factors), 4096):
        stop = min(start + 4096, len(factors))
        offsets = confidence.indptr[start : stop + 1]
        counts = np.diff(offsets)
        active = counts > 0
        begin, end = offsets[0], offsets[-1]
        if begin == end:
            continue
        offsets = offsets[:-1][active] - begin
        local_rows = np.repeat(np.arange(active.sum()), counts[active])
        observed = fixed[confidence.indices[begin:end]]
        weights = confidence.data[begin:end, None]
        extra = observed * (weights - 1)

        def matvec(vectors: np.ndarray) -> np.ndarray:
            dot = np.einsum("ij,ij->i", observed, vectors[local_rows])
            return vectors @ gram + np.add.reduceat(extra * dot[:, None], offsets, axis=0)

        estimate = factors[start:stop][active]
        residual = np.add.reduceat(observed * weights, offsets, axis=0) - matvec(estimate)
        direction = residual.copy()
        norm = np.square(residual).sum(axis=1)
        for _ in range(3):
            product = matvec(direction)
            step = norm / np.maximum(np.einsum("ij,ij->i", direction, product), 1e-12)
            estimate += step[:, None] * direction
            residual -= step[:, None] * product
            next_norm = np.square(residual).sum(axis=1)
            direction = residual + (next_norm / np.maximum(norm, 1e-12))[:, None] * direction
            norm = next_norm
        factors[start:stop][active] = estimate


def _fit_als(
    rows: np.ndarray, item_codes: np.ndarray, n_items: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    users, user_codes = np.unique(rows[:, 4], return_inverse=True)
    strength = np.array([1, 3, 8], dtype=np.float32)[rows[:, 6]]
    weights = csr_matrix((strength, (user_codes, item_codes)), shape=(len(users), n_items))
    weights.data[:] = 1 + 5 * np.log1p(weights.data)
    transpose = weights.T.tocsr()
    user_factors = np.zeros((len(users), _DIM), dtype=np.float32)
    item_factors = rng.standard_normal((n_items, _DIM), dtype=np.float32) * 0.04
    for _ in range(3):
        _als_update(weights, item_factors, user_factors)
        _als_update(transpose, user_factors, item_factors)
    return users, user_factors, item_factors


def _pairs(rows: np.ndarray, item_codes: np.ndarray) -> np.ndarray:
    cat, region, _, _, user, times = rows[:, :6].T
    order = np.lexsort((item_codes, times, user, region, cat))
    cat, region, user, times = (column[order] for column in (cat, region, user, times))
    items = item_codes[order]
    pairs = []
    for lag in (1, 2, 3):
        selection = (
            (cat[:-lag] == cat[lag:])
            & (region[:-lag] == region[lag:])
            & (user[:-lag] == user[lag:])
            & (times[lag:] - times[:-lag] <= 1800)
            & (items[:-lag] != items[lag:])
        )
        pairs.append(np.column_stack((items[:-lag][selection], items[lag:][selection])))
    return np.concatenate(pairs)


def _fit_item2vec(
    pairs: np.ndarray, counts: np.ndarray, rng: np.random.Generator, seed: int
) -> np.ndarray:
    import torch
    from torch.nn import functional as F

    if len(pairs) > 150_000:
        pairs = pairs[rng.choice(len(pairs), 150_000, replace=False)]
    # Keep cold embeddings at zero so that they receive no fusion bonus.
    trained = np.bincount(pairs.ravel(), minlength=len(counts)) > 0
    if not len(pairs):
        return np.zeros((len(counts), _DIM), dtype=np.float32)
    probabilities = torch.from_numpy((counts**0.75 * trained).astype(np.float32))
    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        source = torch.nn.Embedding(len(counts), _DIM, sparse=True)
        context = torch.nn.Embedding(len(counts), _DIM, sparse=True)
        torch.nn.init.normal_(source.weight, std=0.08)
        torch.nn.init.zeros_(context.weight)
        optimizer = torch.optim.SparseAdam([source.weight, context.weight], lr=0.025)
        for _ in range(3):
            order = rng.permutation(len(pairs))
            for start in range(0, len(pairs), 2048):
                left, right = pairs[order[start : start + 2048]].T.copy()
                swap = rng.random(len(left)) < 0.5
                left[swap], right[swap] = right[swap], left[swap]
                negative = torch.multinomial(
                    probabilities, 4 * len(left), replacement=True, generator=generator
                ).reshape(-1, 4)
                vectors = source(torch.from_numpy(left))
                positive = (vectors * context(torch.from_numpy(right))).sum(dim=1)
                negative = (vectors[:, None] * context(negative)).sum(dim=-1)
                loss = F.softplus(-positive).mean() + F.softplus(negative).sum(dim=1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            factors = F.normalize(source.weight + context.weight, dim=-1).numpy()
    factors[~trained] = 0
    return factors


def _lookup(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positions = np.searchsorted(keys, values).clip(max=len(keys) - 1)
    return positions, keys[positions] == values


def fuse(rrf: np.ndarray, latent: np.ndarray) -> np.ndarray:
    order = np.argsort(-rrf, kind="stable")
    scores = np.empty(len(rrf), dtype=np.float64)
    scores[order] = 1 / (20 + np.arange(1, len(order) + 1))
    known = np.flatnonzero(np.isfinite(latent))
    if len(known) > 1 and np.ptp(latent[known]) > 0:
        ranked = known[np.argsort(-latent[known], kind="stable")]
        scores[ranked] += _WEIGHT / (20 + np.arange(1, len(ranked) + 1))
    return scores


def _score_shard(
    rows: np.ndarray, requests: list[Request], seed: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    als = [np.full(len(request.items), np.nan, dtype=np.float32) for request in requests]
    item2vec = [scores.copy() for scores in als]
    if not len(rows):
        return als, item2vec
    _, inverse, counts = np.unique(rows[:, 3], return_inverse=True, return_counts=True)
    rows = rows[counts[inverse] >= 2]
    if not len(rows):
        return als, item2vec
    items, item_codes, counts = np.unique(rows[:, 3], return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    users, user_factors, als_items = _fit_als(rows, item_codes, len(items), rng)
    item_factors = _fit_item2vec(_pairs(rows, item_codes), counts, rng, seed)
    for i, request in enumerate(requests):
        user, known_user = _lookup(users, request.user)
        anchor, known_anchor = _lookup(items, request.anchor)
        codes, known_items = _lookup(items, request.items)
        if known_user:
            als[i][known_items] = als_items[codes[known_items]] @ user_factors[user]
        if known_anchor and np.any(item_factors[anchor]):
            known_items &= np.any(item_factors[codes], axis=1)
            item2vec[i][known_items] = item_factors[codes[known_items]] @ item_factors[anchor]
    return als, item2vec


def run(pool: Path, packed: Path, shard_count: int, seed: int) -> dict:
    import torch

    torch.set_num_threads(2)
    requests = []
    als = []
    item2vec = []
    events = 0
    for shard in range(shard_count):
        current = read_requests(pool / f"{_DAY}-{shard}.bin")
        rows = read_prefix(packed / f"g{shard}.bin")
        events += len(rows)
        a, v = _score_shard(rows, current, seed + shard)
        requests.extend(current)
        als.extend(a)
        item2vec.extend(v)
        print(f"shard {shard}: {len(current)} requests, {len(rows)} prefix events", flush=True)
    if not requests:
        raise ValueError("No day-4 requests in the selected shards")

    labels = np.concatenate([q.labels for q in requests])
    groups = np.array([len(q.items) for q in requests])
    relevant = np.array([q.relevant for q in requests])
    users = np.array([q.user for q in requests])
    rrf = np.concatenate([q.rrf for q in requests])
    baseline = evaluate(labels, rrf, groups, relevant)["ndcg10"]
    result = {
        "day": _DAY,
        "shards": list(range(shard_count)),
        "seed": seed,
        "prefix_events": events,
        "requests": len(requests),
        "candidates": len(labels),
        "positive_candidates": int(labels.sum()),
        "rrf_ndcg10": float(baseline.mean()),
    }
    for name, latent in (("als", als), ("item2vec", item2vec)):
        scores = np.concatenate([fuse(q.rrf, s) for q, s in zip(requests, latent, strict=True)])
        values = evaluate(labels, scores, groups, relevant)["ndcg10"]
        delta, low, high = bootstrap(values - baseline, users, seed)
        result[name] = {
            "ndcg10": float(values.mean()),
            "delta": delta,
            "delta_ci95": [low, high],
            "scored_candidates": int(np.count_nonzero(np.isfinite(np.concatenate(latent)))),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=Path("artifacts/pool500"))
    parser.add_argument("--packed", type=Path, default=Path("artifacts/packed"))
    parser.add_argument("--shards", type=int, choices=range(1, 65), default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.pool, args.packed, args.shards, args.seed), indent=2))


if __name__ == "__main__":
    main()
