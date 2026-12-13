from typing import Dict

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _squared_correlation(observed: np.ndarray, predicted: np.ndarray) -> float:
    observed_centered = observed - observed.mean()
    predicted_centered = predicted - predicted.mean()
    denominator = np.square(observed_centered).sum() * np.square(predicted_centered).sum()
    if denominator == 0:
        return 0.0
    numerator = np.square((observed_centered * predicted_centered).sum())
    return float(numerator / denominator)


def _zero_intercept_squared_correlation(
    observed: np.ndarray, predicted: np.ndarray
) -> float:
    denominator = np.square(predicted).sum()
    if denominator == 0:
        return 0.0
    slope = float((observed * predicted).sum() / denominator)
    total_variation = np.square(observed - observed.mean()).sum()
    if total_variation == 0:
        return 0.0
    residual = np.square(observed - slope * predicted).sum()
    return float(1.0 - residual / total_variation)


def modified_r_squared(observed: np.ndarray, predicted: np.ndarray) -> float:
    r_squared = _squared_correlation(observed, predicted)
    r_zero_squared = _zero_intercept_squared_correlation(observed, predicted)
    return float(r_squared * (1.0 - np.sqrt(abs(r_squared - r_zero_squared))))


class _FenwickTree:
    def __init__(self, size: int):
        self.values = np.zeros(size + 1, dtype=np.int64)

    def add(self, index: int, value: int = 1):
        index += 1
        while index < len(self.values):
            self.values[index] += value
            index += index & -index

    def prefix_sum(self, index: int) -> int:
        total = 0
        index += 1
        while index > 0:
            total += int(self.values[index])
            index -= index & -index
        return total


def concordance_index(observed: np.ndarray, predicted: np.ndarray) -> float:
    """Concordance index excluding pairs tied on the observed value."""

    observed = np.asarray(observed, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if observed.size < 2:
        return 0.5

    _, prediction_ranks = np.unique(predicted, return_inverse=True)
    order = np.argsort(observed, kind="mergesort")
    tree = _FenwickTree(int(prediction_ranks.max()) + 1)
    comparable_pairs = 0
    concordant_score = 0.0
    previous_count = 0
    position = 0

    while position < len(order):
        end = position + 1
        while end < len(order) and observed[order[end]] == observed[order[position]]:
            end += 1

        for sample_index in order[position:end]:
            rank = int(prediction_ranks[sample_index])
            lower = tree.prefix_sum(rank - 1) if rank > 0 else 0
            less_or_equal = tree.prefix_sum(rank)
            equal = less_or_equal - lower
            concordant_score += lower + 0.5 * equal
            comparable_pairs += previous_count

        for sample_index in order[position:end]:
            tree.add(int(prediction_ranks[sample_index]))
            previous_count += 1
        position = end

    if comparable_pairs == 0:
        return 0.5
    return float(concordant_score / comparable_pairs)


def regression_metrics(observed: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    observed = np.asarray(observed, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    mse = float(mean_squared_error(observed, predicted))
    pearson = float(pearsonr(observed, predicted).statistic)
    spearman = float(spearmanr(observed, predicted).statistic)
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(observed, predicted)),
        "pearson": pearson,
        "spearman": spearman,
        "r2": float(r2_score(observed, predicted)),
        "rm2": modified_r_squared(observed, predicted),
        "ci": concordance_index(observed, predicted),
    }

