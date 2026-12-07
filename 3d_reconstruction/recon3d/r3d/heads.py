"""The only trained part: logistic regression on a frozen embedding, C chosen on val AUROC (pattern of baselines/univfd.py)."""
import numpy as np

from .common import auroc


def prepare(X, mode, mu=None, sd=None):
    """Normalize an embedding matrix. mode "l2": unit length rows (embeddings). mode "standard": subtract mu and
    divide by sd per column (the 6 depth statistics); a missing statistic (empty cloud) becomes the train mean."""
    X = np.asarray(X, dtype=np.float64)
    if mode == "l2":
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return np.nan_to_num((X - mu) / sd)


def fit_head(X, meta, C_grid, normalize="l2", verbose=True):
    """Fit on train, choose C by val AUROC.

    Returns (scores, head): decision scores for every row of `meta` (higher = more likely generated) and a dict with
    everything needed to reproduce them from the raw embedding: coef, intercept, C, normalize, mu, sd.
    """
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, dtype=np.float64)
    y, fold = meta.label.values, meta.split.values
    tr, va = fold == "train", fold == "val"
    mu = sd = np.zeros(0)
    if normalize == "standard":
        mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-12     # statistics from the train split only
    X = prepare(X, normalize, mu, sd)
    best, clf, best_C = -1.0, None, None
    for C in C_grid:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
        a = auroc(y[va], m.decision_function(X[va]))
        if verbose:
            print(f"C={C:g}  val AUROC {a:.3f}")
        if a > best:
            best, clf, best_C = a, m, C
    if verbose:
        print(f"best validation AUROC {best:.3f}")
    head = dict(coef=clf.coef_[0], intercept=float(clf.intercept_[0]), C=float(best_C), normalize=normalize,
                mu=mu, sd=sd, val_auroc=float(best))
    return clf.decision_function(X), head


def head_scores(X, head):
    """Scores from a saved head (see fit_head) and a raw embedding matrix; no scikit-learn needed."""
    mode = str(head["normalize"])
    Z = prepare(X, mode, head["mu"], head["sd"])
    return Z @ head["coef"] + float(head["intercept"])
