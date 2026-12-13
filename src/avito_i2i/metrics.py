"""Метрики ранжирования на уровне запроса."""

import numpy as np


def _offsets(groups, size):
    groups = np.asarray(groups)
    if groups.ndim != 1 or (groups.size and groups.dtype.kind not in "iu"):
        raise ValueError("Размеры групп должны быть одномерным массивом целых чисел")
    groups = groups.astype(np.int64, copy=False)
    if np.any(groups < 0) or groups.sum() != size:
        raise ValueError("Размеры групп должны суммироваться до числа кандидатов")
    return np.r_[0, np.cumsum(groups)]


def evaluate(y, scores, groups, n_relevant):
    """Возвращает векторы NDCG@10, Recall@100/300 и Hit@10 в порядке запросов.

    Кандидаты одного запроса идут подряд. При одинаковом скоре сохраняется
    порядок кандидатов. n_relevant включает релевантные объявления, которые
    не попали в кандидаты. Запросы без релевантных объявлений дают нули.
    """
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=np.float64)
    n_relevant = np.asarray(n_relevant)
    if y.ndim != 1 or y.shape != scores.shape or not np.all((y == 0) | (y == 1)):
        raise ValueError("Ожидаются одномерные массивы бинарных меток и скоров")
    offsets = _offsets(groups, y.size)
    n_queries = offsets.size - 1
    if (
        n_relevant.shape != (n_queries,)
        or (n_relevant.size and n_relevant.dtype.kind not in "iu")
        or np.any(n_relevant < 0)
    ):
        raise ValueError("Для каждого запроса нужно неотрицательное целое число релевантных объявлений")

    discount = 1 / np.log2(np.arange(2, 12))
    ideal = np.r_[0, discount.cumsum()]
    ndcg10, recall100, recall300, hit10 = np.zeros((4, n_queries))
    for q, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        relevant = n_relevant[q]
        labels = y[start:end]
        if np.count_nonzero(labels) > relevant:
            raise ValueError("Релевантных кандидатов больше общего числа релевантных объявлений")
        if relevant == 0 or start == end:
            continue
        ranking = np.argsort(-scores[start:end], kind="stable")[:300]
        hits = labels[ranking]
        top10 = hits[:10]
        ndcg10[q] = np.dot(top10, discount[:top10.size]) / ideal[min(relevant, 10)]
        recall100[q] = hits[:100].sum() / relevant
        recall300[q] = hits.sum() / relevant
        hit10[q] = np.any(top10)
    return {"ndcg10": ndcg10, "recall100": recall100, "recall300": recall300, "hit10": hit10}


def zscore(scores, groups):
    """Стандартизует скоры внутри запросов. Постоянные группы дают нули."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError("Ожидается одномерный массив скоров")
    offsets = _offsets(groups, scores.size)
    result = np.zeros_like(scores)
    for start, end in zip(offsets[:-1], offsets[1:]):
        if end - start < 2:
            continue
        group = scores[start:end]
        sigma = group.std()
        if sigma > 0:
            result[start:end] = (group - group.mean()) / sigma
    return result


def bootstrap(delta, users, seed=42):
    """Средняя разница на запрос и 95%-й процентильный интервал по 1000 выборкам.

    В каждой выборке пользователи выбираются с возвращением вместе со всеми
    их запросами. delta содержит попарные разности метрик одного запроса.
    """
    delta = np.asarray(delta, dtype=np.float64)
    users = np.asarray(users)
    if delta.ndim != 1 or delta.shape != users.shape:
        raise ValueError("Ожидаются одномерные массивы разностей и пользователей")
    if not delta.size:
        return (float("nan"),) * 3

    unique_users, inverse = np.unique(users, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    means = np.empty(1000)
    for index in range(means.size):
        sample = rng.integers(unique_users.size, size=unique_users.size)
        means[index] = sums[sample].sum() / counts[sample].sum()
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(delta.mean()), float(lower), float(upper)
