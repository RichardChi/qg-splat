"""TurboQuant vector quantizer — random rotation + per-coordinate scalar codebook.

Key insight: After a random rotation (QR of a d×d Gaussian), the coordinates
of a unit vector in S^{d-1} become nearly independent and Beta-distributed.
Per-coordinate scalar Lloyd-Max quantization is then near-optimal (within
2.7× of the Shannon information-theoretic bound).
"""

import numpy as np

from .codebook import generate_codebook


class TurboQuantizer:
    """Data-oblivious vector quantizer using random rotation + scalar codebook.

    Args:
        d: Dimension of the vectors to quantize.
        b: Bit-width per coordinate (1..8; indices fit in uint8).
        seed: Random seed for reproducible rotation matrix generation.
    """

    def __init__(self, d: int, b: int, seed: int = 0) -> None:
        if b < 1 or b > 8:
            raise ValueError(f"Bit-width b must be in [1, 8], got {b}")
        if d < 1:
            raise ValueError(f"Dimension d must be >= 1, got {d}")
        self.d = d
        self.b = b

        # Random rotation matrix via QR decomposition of a d×d Gaussian.
        # Ensures det(Q) > 0 (proper rotation, not a reflection).
        rng = np.random.default_rng(seed)
        G = rng.standard_normal((d, d))
        Q, _ = np.linalg.qr(G)
        if np.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        self._rotation = Q.astype(np.float64)  # (d, d)

        centroids = generate_codebook(d, b)  # sorted, shape (2^b,)
        self._centroids = centroids.astype(np.float64)

        # Boundaries are midpoints between adjacent centroids; outer bounds are ±∞
        self._boundaries = 0.5 * (centroids[:-1] + centroids[1:])
        self._boundaries.setflags(write=False)

    def quantize(self, vectors: np.ndarray) -> tuple:
        """Quantize vectors to per-coordinate codebook indices plus L2 norms.

        Args:
            vectors: Float array of shape (N, d).

        Returns:
            indices: uint8 array of shape (N, d), each value in [0, 2^b - 1].
            norms:   float32 array of shape (N,), L2 norm of each input vector.
        """
        vectors = np.asarray(vectors, dtype=np.float64)
        N, d = vectors.shape
        if d != self.d:
            raise ValueError(f"Expected d={self.d}, got {d}")

        norms = np.linalg.norm(vectors, axis=1)  # (N,)

        # Normalize to unit sphere; guard against zero vectors
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        unit_vecs = vectors / safe_norms[:, np.newaxis]  # (N, d)

        # Rotate: y = R @ x, equivalently y = X @ R^T for row-vector stacking
        rotated = unit_vecs @ self._rotation.T  # (N, d)

        # Per-coordinate scalar quantization via searchsorted on boundaries
        # np.searchsorted with 'left' side default:
        #   boundaries[k-1] <= coord < boundaries[k]
        # which maps to centroid index k in [0, n_centroids-1]
        indices = np.searchsorted(self._boundaries, rotated).astype(np.uint8)

        return indices, norms.astype(np.float32)

    def dequantize(self, indices: np.ndarray, norms: np.ndarray) -> np.ndarray:
        """Reconstruct vectors from indices and norms.

        Args:
            indices: uint8 array of shape (N, d), values in [0, 2^b - 1].
            norms:   float32 or float64 array of shape (N,).

        Returns:
            Reconstructed float32 array of shape (N, d).
        """
        indices = np.asarray(indices, dtype=np.uint8)
        norms = np.asarray(norms, dtype=np.float64)

        y_hat = self._centroids[indices]  # (N, d)
        x_hat = y_hat @ self._rotation     # (N, d) — inverse rotation
        x_hat *= norms[:, np.newaxis]      # rescale by norms

        return x_hat.astype(np.float32)

    def get_rotation_matrix(self) -> np.ndarray:
        return self._rotation.copy()

    def get_centroids(self) -> np.ndarray:
        return self._centroids.copy()
