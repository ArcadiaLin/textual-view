"""Analysis primitives: missing positives stay undefined, calibration is dev-only."""
import math

import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(scores, labels, l2=1., iterations=50):
    x = np.column_stack([np.asarray(scores), np.ones(len(scores))])
    y = np.asarray(labels, dtype=float)
    weights = np.array([1., float(logit((sum(y) + .5) / (len(y) + 1)))])
    for _ in range(iterations):
        p = sigmoid(x @ weights)
        h = x.T @ ((p * (1 - p))[:, None] * x) + np.diag([l2, 1e-6])
        g = x.T @ (p - y) + np.array([l2 * weights[0], 0.])
        step = np.linalg.solve(h, g)
        # Backtracking prevents divergent Newton updates on sparse targets.
        def loss(w):
            z = x @ w
            return float(np.sum(np.logaddexp(0, z) - y * z) + .5 * l2 * w[0] ** 2)
        scale = 1.
        candidate = weights.copy()
        while scale > 1e-7:
            candidate = weights - scale * step
            candidate[0] = max(candidate[0], 0.)
            if loss(candidate) <= loss(weights) + 1e-10:
                break
            scale /= 2
        if np.max(abs(candidate - weights)) < 1e-7:
            weights = candidate
            break
        weights = candidate
    return weights.tolist()


def apply_platt(scores, weights):
    return sigmoid(np.asarray(scores) * weights[0] + weights[1])


def wilson_upper(errors, count, z=1.96):
    if count == 0:
        return None
    p = errors / count
    return (p + z*z/(2*count) + z * math.sqrt(p*(1-p)/count + z*z/(4*count*count))) / (1 + z*z/count)


def auc(scores, labels):
    positives = [s for s, y in zip(scores, labels) if y == 1]
    negatives = [s for s, y in zip(scores, labels) if y == 0]
    if not positives or not negatives:
        return None
    return sum(float(p > n) + .5 * float(p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))


def summary(probabilities, labels):
    p, y = np.asarray(probabilities, dtype=float), np.asarray(labels, dtype=int)
    if not len(y):
        return {'n': 0}
    pred = p >= .5
    tp, fp = int(np.sum(pred & (y == 1))), int(np.sum(pred & (y == 0)))
    fn, tn = int(np.sum(~pred & (y == 1))), int(np.sum(~pred & (y == 0)))
    clamped = np.clip(p, 1e-8, 1 - 1e-8)
    confidence = np.maximum(p, 1 - p)
    order = sorted(range(len(y)), key=lambda i: (-confidence[i], i))
    curves = []
    for coverage in [.1, .25, .5, .75, 1.]:
        n = max(1, math.ceil(len(y) * coverage))
        indices = order[:n]
        errors = int(sum(pred[i] != y[i] for i in indices))
        curves.append({'coverage': n / len(y), 'n': n, 'error_rate': errors / n, 'wilson_upper': wilson_upper(errors, n)})
    thresholds = []
    for threshold in [.7, .9, .95, .99]:
        selected = confidence >= threshold
        n = int(sum(selected))
        errors = int(sum((pred != y) & selected))
        thresholds.append({'confidence_threshold': threshold, 'n': n, 'coverage': n / len(y),
                           'error_rate': errors / n if n else None, 'wilson_upper': wilson_upper(errors, n)})
    return {'n': len(y), 'positives': int(sum(y)), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'agreement': float(np.mean(pred == y)), 'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'brier': float(np.mean((p - y)**2)), 'nll': float(-np.mean(y*np.log(clamped) + (1-y)*np.log(1-clamped))),
            'auc': auc(p.tolist(), y.tolist()), 'selective_error': curves, 'confidence_checks': thresholds}


def ranking_disagreements(first, second):
    keys = sorted(set(first) & set(second))
    compared = 0
    inversions = 0
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d1, d2 = first[a] - first[b], second[a] - second[b]
            if d1 and d2:
                compared += 1
                inversions += int(d1 * d2 < 0)
    return {'compared_pairs_without_ties': compared, 'inversions': inversions,
            'inversion_rate': inversions / compared if compared else None}


def hard_summary(decisions, labels):
    """Classification only: a Boolean output does not imply 100% confidence."""
    result = summary(decisions, labels)
    for key in ['brier', 'nll', 'selective_error', 'confidence_checks']:
        result.pop(key, None)
    result['uncertainty_scope'] = 'Hard decisions only; no probability or confidence inferred.'
    return result
