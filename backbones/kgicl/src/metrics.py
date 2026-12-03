"""Full-entity, filtered, pessimistic ranking shared with the four baselines."""
import math
import numpy as np


def cal_ranks(scores, labels, filters, return_num_negative=False):
    scores, labels, filters = np.asarray(scores), np.asarray(labels), np.asarray(filters, dtype=bool)
    if scores.ndim != 2 or scores.shape != labels.shape or scores.shape != filters.shape:
        raise ValueError('scores, labels and filters must have the same [queries, entities] shape')
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite entity prediction scores')
    ranks, negatives = [], []
    for row in range(len(scores)):
        # Every positive answer is one ranking task, as in the baseline triple loop.
        for target in np.flatnonzero(labels[row]):
            mask = ~filters[row].copy()
            mask[target] = False
            ranks.append(1 + np.count_nonzero((scores[row] >= scores[row, target]) & mask))
            negatives.append(np.count_nonzero(mask))
    if return_num_negative:
        return np.asarray(ranks, dtype=np.int64), np.asarray(negatives, dtype=np.int64)
    return ranks


def metric_values(ranks, num_negative=None):
    ranks = np.asarray(ranks, dtype=np.int64)
    if not len(ranks):
        raise ValueError('No evaluation queries remain under the selected data policy')
    values = {'mr': float(ranks.mean()), 'mrr': float((1.0 / ranks).mean())}
    values.update({f'hits@{k}': float((ranks <= k).mean()) for k in (1, 3, 5, 10)})
    if num_negative is not None:
        num_negative = np.asarray(num_negative)
        rate = np.divide(ranks - 1, num_negative, out=np.zeros(len(ranks), dtype=float), where=num_negative > 0)
        # Baseline hits@10_50: 50 total candidates, including one positive.
        estimated = sum(math.comb(49, i) * rate ** i * (1 - rate) ** (49 - i) for i in range(10))
        values['hits@10_50'] = float(estimated.mean())
    return values


def cal_performance(ranks):
    metrics = metric_values(ranks)
    return tuple(metrics[key] for key in ('mrr', 'hits@1', 'hits@3', 'hits@5', 'hits@10'))
