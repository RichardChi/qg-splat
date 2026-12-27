"""Lloyd-Max codebook generation for TurboQuant.

For a uniformly distributed unit vector in S^{d-1}, each coordinate follows
the Beta marginal distribution (Lemma 1 of TurboQuant, arXiv:2504.19874):

    f_X(x) = Gamma(d/2) / (sqrt(pi) * Gamma((d-1)/2)) * (1 - x^2)^((d-3)/2)

We compute the Lloyd-Max scalar quantizer that minimizes
    E[(X - Q(X))^2]
under this distribution. The result is a sorted array of 2^b centroids
in [-1, 1] for ambient dimension d and bit-width b.
"""

import numpy as np
from functools import lru_cache
from scipy.special import gammaln


# Dense grid for numerical integration (100k samples ≈ 1e-5 quantisation noise)
_N_GRID = 100_000
_EPS = 1e-9


def beta_pdf(x: float, d: int) -> float:
    """Beta marginal PDF at a single point x in [-1, 1]."""
    if d < 3:
        return 0.5
    x_sq = min(float(x) ** 2, 1.0 - _EPS)
    log_norm = gammaln(d / 2) - 0.5 * np.log(np.pi) - gammaln((d - 1) / 2)
    exponent = (d - 3) / 2
    return float(np.exp(log_norm) * (1.0 - x_sq) ** exponent)


def _beta_pdf_vectorized(x: np.ndarray, d: int) -> np.ndarray:
    """Vectorized Beta marginal PDF for arrays."""
    if d < 3:
        return np.full_like(x, 0.5, dtype=np.float64)
    log_norm = gammaln(d / 2) - 0.5 * np.log(np.pi) - gammaln((d - 1) / 2)
    norm_const = float(np.exp(log_norm))
    exponent = (d - 3) / 2
    x_sq = np.clip(x ** 2, 0.0, 1.0 - _EPS)
    return norm_const * (1.0 - x_sq) ** exponent


@lru_cache(maxsize=256)
def generate_codebook(d: int, b: int) -> np.ndarray:
    """Generate optimal Lloyd-Max codebook for dimension d at bit-width b.

    Returns a sorted numpy array of 2^b centroids in [-1, 1].
    """
    n_centroids = 2 ** b

    x_grid = np.linspace(-1.0 + _EPS, 1.0 - _EPS, _N_GRID)
    pdf_vals = _beta_pdf_vectorized(x_grid, d)

    # Initialize uniformly (excluding endpoints)
    centroids = np.linspace(
        -1.0 + 2.0 / (n_centroids + 1),
        1.0 - 2.0 / (n_centroids + 1),
        n_centroids,
    ).astype(np.float64)

    max_iters = 500
    tol = 1e-10

    for _ in range(max_iters):
        old_centroids = centroids.copy()

        # Cell boundaries = midpoints between adjacent centroids
        boundaries = np.empty(n_centroids + 1, dtype=np.float64)
        boundaries[0] = -1.0
        boundaries[-1] = 1.0
        boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

        # Update each centroid to the PDF-weighted mean in its cell
        new_centroids = np.empty(n_centroids, dtype=np.float64)
        for k in range(n_centroids):
            lo, hi = boundaries[k], boundaries[k + 1]
            mask = (x_grid >= lo) & (x_grid < hi)
            w = pdf_vals[mask]
            xk = x_grid[mask]
            total_weight = w.sum()
            if total_weight > 0:
                new_centroids[k] = (w * xk).sum() / total_weight
            else:
                new_centroids[k] = 0.5 * (lo + hi)

        centroids = new_centroids

        if np.max(np.abs(centroids - old_centroids)) < tol:
            break

    return np.sort(centroids)


@lru_cache(maxsize=256)
def compute_mse_cost(d: int, b: int) -> float:
    """Per-coordinate MSE cost C(f_X, b) for quantizing the Beta marginal.

    Multiply by d to get the total MSE for a unit-norm vector.
    """
    centroids = generate_codebook(d, b)
    n_centroids = len(centroids)

    x_grid = np.linspace(-1.0 + _EPS, 1.0 - _EPS, _N_GRID)
    pdf_vals = _beta_pdf_vectorized(x_grid, d)
    dx = x_grid[1] - x_grid[0]

    boundaries = np.empty(n_centroids + 1, dtype=np.float64)
    boundaries[0] = -1.0
    boundaries[-1] = 1.0
    boundaries[1:-1] = 0.5 * (centroids[:-1] + centroids[1:])

    mse = 0.0
    for k in range(n_centroids):
        lo, hi = boundaries[k], boundaries[k + 1]
        mask = (x_grid >= lo) & (x_grid < hi)
        w = pdf_vals[mask]
        xk = x_grid[mask]
        mse += (w * (xk - centroids[k]) ** 2).sum()

    return float(mse * dx)
