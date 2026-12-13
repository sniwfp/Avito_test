import numpy as np
import pytest

from avito_i2i.rank import load, predict, save, train


@pytest.fixture
def ranking_data():
    groups = np.tile([1, 5, 3, 6], 8)
    X = np.random.default_rng(42).normal(size=(groups.sum(), 4)).astype(np.float32)
    y = np.zeros(len(X), dtype=np.uint8)
    starts = np.cumsum(groups) - groups
    for start, size in zip(starts, groups, strict=True):
        y[start + X[start : start + size, 0].argmax()] = 1
    X[0, 1] = np.nan
    return X, y, groups


@pytest.mark.parametrize("kind", ["cat", "lgb", "yeti", "nn"])
def test_rank_model_round_trip(kind, ranking_data, tmp_path):
    X, y, groups = ranking_data
    model = train(X, y, groups, kind)
    scores = predict(model, X, groups, kind)
    assert scores.shape == y.shape
    assert np.isfinite(scores).all()
    assert scores[y == 1].mean() > scores[y == 0].mean()

    path = tmp_path / kind
    save(model, path, kind)
    np.testing.assert_allclose(predict(load(path, kind), X, groups, kind), scores)


def test_attention_is_permutation_equivariant_within_a_request(ranking_data):
    X, y, groups = ranking_data
    model = train(X, y, groups, "nn", seed=7)
    repeat = train(X, y, groups, "nn", seed=7)
    scores = predict(model, X, groups, "nn")
    np.testing.assert_array_equal(predict(repeat, X, groups, "nn"), scores)

    order = np.arange(len(X))
    order[1:6] = order[1:6][::-1]
    np.testing.assert_allclose(
        predict(model, X[order], groups, "nn"), scores[order], atol=1e-6
    )


def test_train_rejects_misaligned_groups(ranking_data):
    X, y, groups = ranking_data
    with pytest.raises(ValueError, match="sum"):
        train(X, y, groups[:-1], "nn")


@pytest.mark.parametrize("kind", ["cat", "yeti"])
def test_catboost_accepts_all_singleton_positive_requests(kind):
    X = np.arange(12, dtype=np.float32).reshape(3, 4)
    groups = np.ones(3, dtype=np.int64)
    model = train(X, np.ones(3, dtype=np.uint8), groups, kind)
    scores = predict(model, X, groups, kind)
    assert scores.shape == (3,)
    assert np.isfinite(scores).all()
