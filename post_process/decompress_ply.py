#!/usr/bin/env python3
"""Decompress a .tsv4 / .npz TurboQuant container back to a PLY file.

Reconstructs every attribute:
    - SH rest: inverse-rotation centroid lookup using the stored rotation
      matrix and centroid table.
    - Other standard attrs: uniform dequantize with stored (vmin, scale).
    - Extras (filter_3D, level, sk_max, sk_min): copied verbatim if present.

"""

import os
import numpy as np

from .ply_io import save_ply, standard_arrays_to_attrs
from .turbo_quant import (
    unpack_indices, delta_decode, byte_unshuffle,
    load_compressed as load_zstd,
)


SH_BAND_DIMS = {0: 0, 1: 9, 2: 24, 3: 45}


def _load_data(path: str):
    """Load a .tsv4 or .npz container into a plain dict of arrays."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == b"TSv4":
        return load_zstd(path)
    npz = np.load(path)
    # NpzFile has a .files attribute and supports dict(); convert eagerly
    # so subsequent code can iterate with .files without surprises.
    return {name: np.asarray(npz[name]) for name in npz.files}


def _scalar(data, key, default=None):
    """Extract scalar value (handling 0-d arrays)."""
    if key not in data:
        return default
    v = data[key]
    return v.item() if hasattr(v, "item") else v


def decompress_ply(compressed_path: str, output_path: str) -> dict:
    """Decompress a container back to a 3DGS-compatible PLY file."""
    data = _load_data(compressed_path)

    N = int(_scalar(data, "n_gaussians"))
    d = int(_scalar(data, "sh_d"))
    sh_degree = int(_scalar(data, "sh_degree", 3))
    sh_bits = int(_scalar(data, "sh_bits", 3))

    sh_packed = bool(_scalar(data, "sh_packed", 0))
    is_byte_shuffled = bool(_scalar(data, "byte_shuffled", 0))
    is_delta = bool(_scalar(data, "delta_coded", 0))

    # --- SH rest: inverse TurboQuant ---
    if d > 0:
        sh_indices_raw = data["sh_indices"]
        sh_norms_raw = data["sh_norms"]
        if is_byte_shuffled:
            sh_norms_raw = np.frombuffer(
                byte_unshuffle(sh_norms_raw.flatten(), np.float16).tobytes(),
                dtype=np.float16,
            )
        sh_norms = sh_norms_raw.astype(np.float32)

        sh_rotation = data["sh_rotation"].astype(np.float64)  # (D, D)
        sh_centroids = data["sh_centroids"].astype(np.float64)  # (2^b,)

        if sh_packed:
            orig_shape = tuple(int(s) for s in data["sh_indices_shape"])
            orig_len = 1
            for s in orig_shape:
                orig_len *= s
            sh_indices = unpack_indices(sh_indices_raw.flatten(), orig_len, sh_bits)
            sh_indices = sh_indices.reshape(orig_shape)
        else:
            sh_indices = sh_indices_raw  # (N, D) uint8

        # y_hat = centroids[indices]; x_hat = y_hat @ R (inverse rotation)
        y_hat = sh_centroids[sh_indices]
        x_hat = y_hat @ sh_rotation
        sh_rest_truncated = (x_hat * sh_norms[:, np.newaxis]).astype(np.float32)
    else:
        sh_rest_truncated = np.zeros((N, 0), dtype=np.float32)

    # Zero-pad sh_rest to 45 dims if truncated
    full_sh_dim = SH_BAND_DIMS[3]
    if d < full_sh_dim:
        sh_rest = np.zeros((N, full_sh_dim), dtype=np.float32)
        if d > 0:
            sh_rest[:, :d] = sh_rest_truncated
    else:
        sh_rest = sh_rest_truncated

    # --- Uniform dequantize other attrs ---
    def _dequant(name):
        # Lossless float32 pass-through (bits=32 sentinel): data was stored raw.
        bits = int(_scalar(data, f"{name}_bits"))
        passthrough = bool(_scalar(data, f"{name}_float_passthrough", 0))
        if passthrough or bits >= 32:
            # Float pass-through: stored verbatim (no byte-shuffle even when zstd flag is set).
            raw = data[f"{name}_idx"]
            shape = tuple(int(s) for s in data[f"{name}_shape"])
            arr = np.asarray(raw, dtype=np.float32).reshape(shape)
            return arr.astype(np.float32)

        idx_raw = data[f"{name}_idx"]
        shape = tuple(int(s) for s in data[f"{name}_shape"])
        if is_byte_shuffled:
            dtype_key = f"{name}_idx_dtype"
            if dtype_key in data:
                orig_dtype = bytes(data[dtype_key].tolist()).decode("utf-8")
            else:
                orig_dtype = "uint16"
            idx = np.frombuffer(
                byte_unshuffle(idx_raw.flatten(), np.dtype(orig_dtype)).tobytes(),
                dtype=np.dtype(orig_dtype),
            ).reshape(shape)
        else:
            idx = idx_raw

        if is_delta and name == "pos":
            # delta_decode cumsum overflows for >16 bit indices, so we use uint32 target.
            target_dtype = np.uint16 if bits <= 16 else np.uint32
            idx = delta_decode(idx, target_dtype=target_dtype)

        vmin = float(_scalar(data, f"{name}_vmin"))
        scale = float(_scalar(data, f"{name}_scale"))
        recon = (idx.astype(np.float32) * scale + vmin).astype(np.float32)
        return recon.reshape(shape)

    arrays = {
        "xyz": _dequant("pos"),
        "sh_dc": _dequant("dc"),
        "scales": _dequant("scale"),
        "rotations": _dequant("rot"),
        "opacity": _dequant("opacity"),
        "sh_rest": sh_rest,
        "extras": {},
    }

    # --- Extras (filter_3D, level, sk_max, sk_min, ...) ---
    has_extras = bool(_scalar(data, "has_extras", 0))
    if has_extras:
        for k in list(data.keys()):
            if k.startswith("extra_"):
                name = k[len("extra_"):]
                arrays["extras"][name] = np.asarray(data[k]).astype(np.float32)

    # --- Save PLY ---
    attrs = standard_arrays_to_attrs(arrays)
    save_ply(output_path, attrs)

    return {
        "n_gaussians": N,
        "sh_d": d,
        "sh_degree": sh_degree,
    }
