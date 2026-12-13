import struct

import numpy as np
from scipy.sparse import csr_matrix

from avito_i2i.latent import _als_update, _pairs, fuse, read_prefix, read_requests


def test_request_reader_keeps_rrf_top100_and_skips_the_rest(tmp_path):
    path = tmp_path / "4-0.bin"
    with path.open("wb") as file:
        file.write(struct.pack("<5i", 11, 12, -1, 2, 103))
        for index in range(103):
            features = [1 / (index + 1), *([0.0] * 59)]
            file.write(struct.pack("<2i60f", index, int(index == 102), *features))
        file.write(struct.pack("<5i", 21, 22, -1, 1, 0))

    first, second = read_requests(path)
    np.testing.assert_array_equal(first.items, np.arange(100))
    np.testing.assert_allclose(first.rrf, 1 / np.arange(1, 101))
    assert first.relevant == 2
    assert first.labels.sum() == 0
    assert second.user == 21
    assert second.items.size == 0


def test_prefix_and_pairs_exclude_future_and_cross_session_events(tmp_path):
    path = tmp_path / "g0.bin"
    rows = np.array(
        [
            [1, 2, 3, 100, 10, -346000, 0, 1, 14],
            [1, 2, 3, 101, 10, -345601, 1, 4, 4],
            [1, 2, 3, 102, 10, -345600, 2, 1, 14],
            [1, 2, 3, 103, 10, -350001, 0, 1, 14],
            [1, 2, 3, 104, 10, -345601, 0, 5, 14],
            [1, 2, 3, 105, 10, -345601, 0, 0, 0],
            [1, 2, 3, 106, 11, -345601, 0, 1, 14],
            [9, 2, 3, 107, 10, -345601, 0, 1, 14],
        ],
        dtype="<i4",
    )
    rows.tofile(path)
    prefix = read_prefix(path)
    np.testing.assert_array_equal(prefix[:, 3], [100, 101, 103, 106, 107])
    np.testing.assert_array_equal(_pairs(prefix, prefix[:, 3]), [[100, 101]])


def test_fusion_preserves_rrf_order_without_latent_scores():
    rrf = np.array([0.75, 0.5, 0.5, 0.1])
    fallback = fuse(rrf, np.full(4, np.nan))
    np.testing.assert_array_equal(np.argsort(-fallback), [0, 1, 2, 3])
    assert fuse(rrf, np.array([0.0, 1.0, np.nan, np.nan]))[1] > fallback[1]


def test_als_update_matches_single_observation_ridge_problem():
    fixed = np.eye(12, dtype=np.float32)
    confidence = csr_matrix(([5.0], ([0], [2])), shape=(2, 12), dtype=np.float32)
    factors = np.zeros((2, 12), dtype=np.float32)
    _als_update(confidence, fixed, factors)
    expected = factors.copy()
    expected[:] = 0
    expected[0, 2] = 5 / 5.15
    np.testing.assert_allclose(factors, expected)
