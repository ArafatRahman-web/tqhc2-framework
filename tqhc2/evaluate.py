"""Evaluation: metrics, threshold, attack success rate and statistics.

In:  true labels, predicted P(c2), decisions, and the cell of each test flow.
Out: plain numbers and dicts, written to results.csv by the harness.
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, f1_score

GRID = np.linspace(0.05, 0.95, 19)


def choose_threshold(y, p, grid=GRID):
    """Threshold that maximises macro-F1 on validation data; 0.5 if validation has one class.

    Several thresholds often tie, because C2 is easy to separate inside one testbed. The middle
    of the longest run of tied thresholds is used, so that the choice does not sit at the edge
    of the grid (0.05), where almost any unfamiliar flow would be called C2."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return 0.5
    f1 = np.array([f1_score(y, p >= t, average="macro") for t in grid])
    best = np.flatnonzero(f1 >= f1.max() - 1e-12)
    run = max(np.split(best, np.flatnonzero(np.diff(best) > 1) + 1), key=len)
    return float(grid[run[len(run) // 2]])


def counts(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return dict(tp=int(((y == 1) & (pred == 1)).sum()), fp=int(((y == 0) & (pred == 1)).sum()),
                fn=int(((y == 1) & (pred == 0)).sum()), tn=int(((y == 0) & (pred == 0)).sum()))


def macro_f1_from_counts(tp, fp, fn, tn):
    f_pos = 2 * tp / max(2 * tp + fp + fn, 1)
    f_neg = 2 * tn / max(2 * tn + fn + fp, 1)
    return (f_pos + f_neg) / 2


def metrics(y, p, threshold):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    c = counts(y, pred)
    return dict(macro_f1=macro_f1_from_counts(**c),
                pr_auc=float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
                fpr=c["fp"] / max(c["fp"] + c["tn"], 1), c2_recall=c["tp"] / max(c["tp"] + c["fn"], 1),
                n_test=len(y), n_c2=int(y.sum()), **c)


def attack_success_rate(y, pred_clean, pred_adv):
    """Share of C2 flows detected when clean that are missed after the perturbation."""
    y, pc, pa = map(np.asarray, (y, pred_clean, pred_adv))
    caught = (y == 1) & (pc == 1)
    return float(((pa == 0) & caught).sum() / caught.sum()) if caught.any() else np.nan


def cluster_bootstrap_ci(y, pred, groups, n_boot=1000, seed=0, level=0.95):
    """95% CI of macro-F1, resampling whole cells: flows of one cell are not independent."""
    y, pred, groups = map(np.asarray, (y, pred, groups))
    cells = np.unique(groups)
    if len(cells) < 2:
        return (np.nan, np.nan)
    per = np.array([[v for v in counts(y[groups == g], pred[groups == g]).values()] for g in cells])
    rng = np.random.default_rng(seed)
    stats = [macro_f1_from_counts(*per[rng.integers(0, len(cells), len(cells))].sum(0)) for _ in range(n_boot)]
    a = (1 - level) / 2
    return (float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a)))


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on the flows where exactly one detector is correct."""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    ok_a, ok_b = a == y, b == y
    n01, n10 = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(a_only=n01, b_only=n10, p=float(p))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
