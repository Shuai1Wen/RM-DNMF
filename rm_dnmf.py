"""Two-layer RM-DNMF for nonnegative spatial expression matrices."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

EPS = 1e-10


def _pretrain(x, ranks, steps, seed):
    # Local legacy RNG preserves the initialization order of the reference code.
    rng = np.random.RandomState(seed)
    bases, codes = [], []
    for rank in ranks:
        h = rng.rand(x.shape[0], rank)
        v = rng.rand(rank, x.shape[1])
        for _ in range(steps):
            h = np.maximum(h * (x @ v.T) / np.maximum(h @ (v @ v.T), 1e-300), EPS)
            v = np.maximum(v * (h.T @ x) / np.maximum(h.T @ h @ v, 1e-300), EPS)
        bases.append(h)
        codes.append(v)
        x = v
    return (*bases, *codes)


def _weighted_expression(x, xy, sigma):
    """Return Y such that the gene similarity matrix is Y.T @ Y."""
    n, genes = x.shape
    weights = np.exp(-(cdist(xy, xy) ** 2) / (2 * sigma**2))
    diagonal = np.count_nonzero(weights) == n
    weighted = np.empty_like(x)
    for start in range(0, n, 120):
        rows = slice(start, start + 120)
        local = x[rows] if diagonal else weights[rows] @ x
        weighted[rows] = x[rows] * softmax(local / np.sqrt(genes), axis=1)
    return weighted


def _residual(x, embedding, codes):
    squared = np.empty(len(x))
    for start in range(0, len(x), 160):
        rows = slice(start, start + 160)
        error = x[rows] - embedding[rows] @ codes
        squared[rows] = np.einsum("ij,ij->i", error, error)
    return 0.5 / np.sqrt(squared[:, None] + EPS), squared.sum()


def _sq(a):
    return np.einsum("ij,ij->", a, a)


def fit(
    expression,
    coordinates,
    ranks=(150, 5),
    *,
    seed=50,
    pretrain_iter=1000,
    max_iter=200,
    patience=5,
    min_delta=1e-4,
    sigma=1.0,
    alpha=0.1,
    beta=0.1,
    nu=1.0,
    renyi_alpha=0.1,
    renyi_lambda=0.1,
    lambda_grassmann=1.0
):
    """Return spot embedding Z, final gene coefficients V and objective history.

    Expression has shape (spots, genes). Coordinates must follow the same spot
    order. The two ranks specify the hidden and output dimensions, respectively.
    """
    x = np.asarray(expression, dtype=np.float64)
    xy = np.asarray(coordinates, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or x.min() < 0 or x.max() == 0:
        raise ValueError(
            "Expected a finite nonnegative 2D expression matrix with positive signal."
        )
    if xy.ndim != 2 or len(xy) != len(x) or not xy.shape[1] or not np.isfinite(xy).all():
        raise ValueError("Provide one finite coordinate row per expression row.")
    if len(ranks) != 2 or any(
        type(k) is bool or not isinstance(k, (int, np.integer)) or k < 1
        for k in (*ranks, pretrain_iter, max_iter, patience)
    ):
        raise ValueError(
            "Use two positive integer ranks and positive iteration counts and patience."
        )
    if not ranks[1] <= ranks[0] <= min(x.shape):
        raise ValueError("Require output rank <= hidden rank <= min(spots, genes).")
    if any(
        not np.isfinite(a) or a < 0
        for a in (
            alpha,
            beta,
            nu,
            renyi_lambda,
            lambda_grassmann,
            min_delta,
            sigma,
            renyi_alpha,
        )
    ):
        raise ValueError("Weights, scale, order and tolerance must be finite and nonnegative.")
    if sigma == 0 or renyi_alpha in (0, 1):
        raise ValueError("Use sigma > 0 and a positive Renyi order different from 1.")

    genes = x.shape[1]
    q, eta = renyi_alpha, lambda_grassmann
    h, b, u, v = _pretrain(x, ranks, pretrain_iter, seed)
    y = _weighted_expression(x, xy, sigma)
    degree = y.T @ y.sum(axis=1)

    def update(basis, code, projected, weights):
        weighted_basis = weights * basis
        totals = code.sum(axis=1, keepdims=True)
        # The full thin SVD reconstruction in the original update equals code.
        num = (
            (x.T @ weighted_basis).T
            + alpha * (projected @ y)
            + (beta + nu) * code
            + 2 * eta * code
        )
        den = (
            (weighted_basis.T @ basis) @ code
            + alpha * code * degree
            + beta * totals / genes
            + nu * totals
            + 2 * eta * code
        )
        mass = code.sum() + EPS
        prob = code / mass
        moment = np.sum(prob**q)
        scale = renyi_lambda * q / ((1 - q) * mass * moment + EPS)
        grad = scale * (np.maximum(prob, EPS) ** (q - 1) - moment)
        num += np.maximum(0.0, -grad)
        den += np.maximum(0.0, grad)
        new = code * np.sqrt(np.maximum(num / np.maximum(den, EPS), EPS))
        return new, eta * _sq(new - code)

    def penalty(code, projected):
        totals = code.sum(axis=1)
        graph = np.einsum("ij,ij->j", code, code) @ degree - _sq(projected)
        orth = _sq(code @ code.T) - 2 * _sq(code) + genes
        prob = code / (code.sum() + EPS)
        entropy = np.log(np.sum(prob**q) + EPS) / (1 - q)
        return (
            alpha * graph
            + beta * (totals @ totals) / genes
            + nu * orth
            - renyi_lambda * entropy
        )

    weights, _ = _residual(x, h @ b, v)
    uy, vy = u @ y.T, v @ y.T
    best, wait, history = np.inf, 0, []
    for _ in range(max_iter):
        xv, vv = x @ v.T, v @ v.T
        h *= np.sqrt((weights * (xv @ b.T)) / np.maximum(weights * (h @ ((b @ vv) @ b.T)), EPS))
        u, step_u = update(h, u, uy, weights)
        wh = weights * h
        b *= np.sqrt((wh.T @ xv) / np.maximum((wh.T @ h) @ (b @ vv), EPS))
        z = h @ b
        v, step_v = update(z, v, vy, weights)
        weights, loss = _residual(x, z, v)
        uy, vy = u @ y.T, v @ y.T
        objective = loss + penalty(u, uy) + penalty(v, vy) + step_u + step_v
        if not np.isfinite(objective):
            raise FloatingPointError("Non-finite objective. Check data scale and parameters.")
        history.append(objective)
        if len(history) > 1 and abs(objective - history[-2]) < min_delta * abs(history[-2]):
            break
        if objective < best:
            best, wait = objective, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return z, v, np.asarray(history)
