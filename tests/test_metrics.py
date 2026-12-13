import numpy as np

from avito_i2i.metrics import bootstrap, evaluate, zscore


def test_evaluate_uses_all_relevant_items_and_preserves_ties():
    scores = np.zeros(305)
    labels = np.zeros(305)
    labels[[1, 100, 299, 300, 303]] = 1
    metrics = evaluate(labels, scores, [303, 2, 0], [5, 1, 2])

    discount = 1 / np.log2(np.arange(2, 7))
    np.testing.assert_allclose(metrics["ndcg10"], [discount[1] / discount.sum(), 1, 0])
    np.testing.assert_allclose(metrics["recall100"], [1 / 5, 1, 0])
    np.testing.assert_allclose(metrics["recall300"], [3 / 5, 1, 0])
    np.testing.assert_array_equal(metrics["hit10"], [1, 1, 0])


def test_zscore_handles_empty_and_constant_groups():
    np.testing.assert_allclose(zscore([1, 3, 5, 5, -3], [2, 0, 2, 1]), [-1, 1, 0, 0, 0])


def test_bootstrap_resamples_entire_users_and_reports_request_mean():
    mean, lower, upper = bootstrap([2, 4, 0], [7, 7, -9])
    assert (mean, lower, upper) == (2.0, 0.0, 3.0)
    assert bootstrap([2, 4], [7, 7]) == (3.0, 3.0, 3.0)
