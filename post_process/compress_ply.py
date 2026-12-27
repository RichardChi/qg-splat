#!/usr/bin/env python3
"""Compress a Mini-Splatting PLY file with TurboQuant as a post-processing step.

Pipeline:
    PLY → flat attributes
        → optional Gaussian pruning (importance = opacity * geo_mean(scale))
        → optional SH band truncation
        → Morton sort (only when entropy='zstd')
        → SH rest: TurboQuant (random rotation + Lloyd-Max scalar quantization)
        → other attrs: per-attribute min/max uniform scalar quantization
        → Morton sort + sub-byte bit-pack + delta + byte-shuffle
        → zstd (or plain npz) container → .tsv4 / .npz file

"""

import os
import time
import numpy as np

from .ply_io import load_ply, save_ply, get_standard_arrays, standard_arrays_to_attrs
from .turbo_quant import (
    TurboQuantizer,
    morton_sort_gaussians,
    morton_encode_3d,
    pack_indices, delta_encode, byte_shuffle,
    save_compressed as save_zstd,
)


# SH band structure: index ranges within sh_rest (N, 45) for degree-3 SH:
#   Band l=1: indices 0:9
#   Band l=2: indices 9:24
#   Band l=3: indices 24:45
SH_BAND_DIMS = {0: 0, 1: 9, 2: 24, 3: 45}


# ---------------------------------------------------------------------------
# Uniform scalar quantization (per attribute)
# ---------------------------------------------------------------------------

def _uniform_quantize(values: np.ndarray, bits: int):
    """Min/max uniform scalar quantization.

    Returns:
        indices: integer array (same shape), values in [0, 2^bits - 1].
        vmin:    Float scalar, minimum of values.
        scale:   Float scalar, (vmax - vmin) / (2^bits - 1).

    Notes:
        Storage dtype scales with bit-width:
            ≤ 8 bits  → uint8
            ≤ 16 bits → uint16
            ≤ 32 bits → uint32
        Caller is responsible for matching dtype on dequantize.
    """
    n_levels = 2 ** bits - 1
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if vmax <= vmin:
        return np.zeros(values.shape, dtype=np.uint16), vmin, 1.0
    scale = (vmax - vmin) / n_levels
    indices = np.clip(np.round((values - vmin) / scale), 0, n_levels)
    if bits <= 8:
        indices = indices.astype(np.uint8)
    elif bits <= 16:
        indices = indices.astype(np.uint16)
    else:
        indices = indices.astype(np.uint32)
    return indices, vmin, scale


def _uniform_dequantize(indices: np.ndarray, vmin: float, scale: float):
    return (indices.astype(np.float32) * scale + vmin).astype(np.float32)


# ---------------------------------------------------------------------------
# Gaussian pruning
# ---------------------------------------------------------------------------

def _prune_gaussians(arrays: dict, prune_ratio: float) -> dict:
    """Remove low-importance Gaussians: importance = sigmoid(opacity) * geo_mean(scale).

    Importance proxies "visual contribution": high-opacity, mid-size Gaussians survive.
    """
    if prune_ratio <= 0:
        return arrays

    opacity = 1.0 / (1.0 + np.exp(-arrays["opacity"].flatten()))
    scales_exp = np.exp(arrays["scales"])
    geo_mean = np.prod(scales_exp, axis=1) ** (1.0 / 3.0)
    importance = opacity * geo_mean

    n_total = len(importance)
    n_keep = max(int(n_total * (1 - prune_ratio)), 1)
    keep_idx = np.sort(np.argsort(importance)[-n_keep:])

    pruned = {}
    for k, v in arrays.items():
        if k == "extras":
            pruned[k] = {ek: ev[keep_idx] for ek, ev in v.items()}
        else:
            pruned[k] = v[keep_idx]
    return pruned


# ---------------------------------------------------------------------------
# SH band truncation
# ---------------------------------------------------------------------------

def _truncate_sh(arrays: dict, sh_degree: int) -> dict:
    if sh_degree >= 3:
        return arrays
    keep_dims = SH_BAND_DIMS[sh_degree]
    arrays = dict(arrays)
    if keep_dims == 0:
        arrays["sh_rest"] = np.zeros((arrays["sh_rest"].shape[0], 0), dtype=np.float32)
    else:
        arrays["sh_rest"] = arrays["sh_rest"][:, :keep_dims].copy()
    return arrays


# ---------------------------------------------------------------------------
# Main compression entry
# ---------------------------------------------------------------------------

def compress_ply(
    ply_path: str,
    output_path: str,
    sh_bits: int = 4,
    pos_bits: int = 16,
    dc_bits: int = 16,
    scale_bits: int = 16,
    rot_bits: int = 8,
    opacity_bits: int = 8,
    prune_ratio: float = 0.0,
    sh_degree: int = 3,
    seed: int = 0,
    entropy: str = "zstd",
    compression_level: int = 19,
    zstd_level: int = None,  # legacy alias for compression_level
    keep_extras_uncompressed: bool = True,
) -> dict:
    """Compress a PLY file to a compact .tsv4 / .npz container.

    Args:
        ply_path: Path to input 3DGS PLY file.
        output_path: Where to write the compressed container.
        sh_bits: Bit-width for SH rest coefficients (TurboQuant).
        pos_bits, dc_bits, scale_bits, rot_bits, opacity_bits: uniform-quant bit widths.
        prune_ratio: Fraction of Gaussians to remove (0.0 = none).
        sh_degree: Max SH degree to keep (3=all, 2=drop band3, 1=band1 only, 0=DC only).
        seed: Random seed for TurboQuantizer (rotation reproducibility).
        entropy: "zstd" (default; Morton + bit-pack + zstd) or "npz" (no preprocessing).
        compression_level: zstd level 1-22.
        keep_extras_uncompressed: If True (default), store filter_3D / level /
            sk_max / sk_min as plain float32 in the container without quantization.
            These are tiny (~12 bytes/Gaussian total) and quantizing them is risky.

    Returns:
        Stats dict: {n_gaussians, n_original, original_size_bytes,
                     compressed_size_bytes, compression_ratio, compression_time_s}.
    """
    if zstd_level is not None:
        compression_level = zstd_level

    t0 = time.perf_counter()

    attrs = load_ply(ply_path)
    arrays = get_standard_arrays(attrs)
    n_original = arrays["xyz"].shape[0]

    # Reference size = sum of float32 attributes (we will report this as original).
    original_size = sum(a.nbytes for k, a in arrays.items() if k != "extras")
    original_size += sum(a.nbytes for a in arrays.get("extras", {}).values())

    # --- Pruning ---
    if prune_ratio > 0:
        arrays = _prune_gaussians(arrays, prune_ratio)

    # --- SH truncation ---
    if sh_degree < 3:
        arrays = _truncate_sh(arrays, sh_degree)

    # --- Morton sort (only with zstd backend) ---
    use_zstd = (entropy == "zstd")
    if use_zstd:
        xyz = arrays["xyz"]
        bbox_min = xyz.min(axis=0)
        bbox_size = np.maximum(xyz.max(axis=0) - bbox_min, 1e-6)
        grid = ((xyz - bbox_min) / bbox_size * (2**21 - 1)).astype(np.int64)
        grid = np.clip(grid, 0, 2**21 - 1)
        codes = morton_encode_3d(grid[:, 0], grid[:, 1], grid[:, 2])
        order = np.argsort(codes)
        for k, v in arrays.items():
            if k == "extras":
                continue
            arrays[k] = v[order]
        arrays["extras"] = {ek: ev[order] for ek, ev in arrays["extras"].items()}

    N = arrays["xyz"].shape[0]

    # --- SH rest: TurboQuant ---
    sh_rest = arrays["sh_rest"]
    d = sh_rest.shape[1]
    if d > 0:
        tq = TurboQuantizer(d=d, b=sh_bits, seed=seed)
        sh_indices, sh_norms = tq.quantize(sh_rest)
        sh_rotation = tq.get_rotation_matrix().astype(np.float32)
        sh_centroids = tq.get_centroids().astype(np.float32)
        # norms → float16 (saves 50%, error <0.01%)
        sh_norms = sh_norms.astype(np.float16)
    else:
        sh_indices = np.zeros((N, 0), dtype=np.uint8)
        sh_norms = np.zeros(N, dtype=np.float16)
        sh_rotation = np.zeros((0, 0), dtype=np.float32)
        sh_centroids = np.zeros(0, dtype=np.float32)

    # --- Uniform quantize other standard attrs ---
    def _q(values, bits, name):
        # Raw floats bypass integer quantization, including temporary casts.
        if bits >= 32:
            idx, vmin, scale = values.astype(np.float32), 0.0, 1.0
        else:
            idx, vmin, scale = _uniform_quantize(values, bits)
        return {
            f"{name}_idx": idx,
            f"{name}_vmin": np.float32(vmin),
            f"{name}_scale": np.float32(scale),
            f"{name}_bits": np.uint8(bits),
            f"{name}_shape": np.array(values.shape, dtype=np.int32),
        }

    save_dict = {
        "sh_indices": sh_indices,
        "sh_norms": sh_norms,
        "sh_rotation": sh_rotation,
        "sh_centroids": sh_centroids,
        "sh_bits": np.uint8(sh_bits),
        "sh_d": np.int32(d),
        "sh_degree": np.uint8(sh_degree),
        "n_gaussians": np.int32(N),
    }
    save_dict.update(_q(arrays["xyz"], pos_bits, "pos"))
    save_dict.update(_q(arrays["sh_dc"], dc_bits, "dc"))
    save_dict.update(_q(arrays["scales"], scale_bits, "scale"))
    save_dict.update(_q(arrays["rotations"], rot_bits, "rot"))
    save_dict.update(_q(arrays["opacity"], opacity_bits, "opacity"))

    for key in ("pos", "dc", "scale", "rot", "opacity"):
        if save_dict[f"{key}_bits"] >= 32:
            save_dict[f"{key}_float_passthrough"] = np.uint8(1)

    # --- Extras (filter_3D, level, sk_max, sk_min, ...) ---
    # Carry as raw float32 unless the caller opted in to quantization (default off).
    if keep_extras_uncompressed:
        for ename, earr in arrays.get("extras", {}).items():
            arr = earr
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            save_dict[f"extra_{ename}"] = arr.astype(np.float32)
        save_dict["has_extras"] = np.uint8(1 if arrays.get("extras") else 0)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # --- zstd pre-processing ---
    if use_zstd:
        # Bit-pack SH indices if sub-byte
        if d > 0 and sh_bits <= 4:
            packed, orig_len = pack_indices(sh_indices, sh_bits)
            save_dict["sh_indices"] = packed
            save_dict["sh_indices_shape"] = np.array(sh_indices.shape, dtype=np.int32)
            save_dict["sh_packed"] = np.uint8(1)
        else:
            save_dict["sh_packed"] = np.uint8(0)

        # Delta-encode position indices (skip if pos_bits>=32 pass-through or >16 bits
        # since int16 delta overflows).
        if not (pos_bits >= 32) and pos_bits <= 16:
            save_dict["pos_idx"] = delta_encode(save_dict["pos_idx"])

        # Byte-shuffle multi-byte arrays (skip any field with float_passthrough)
        for prefix in ("pos", "dc", "scale", "rot", "opacity"):
            key = f"{prefix}_idx"
            passthrough = save_dict.get(f"{prefix}_float_passthrough", np.uint8(0))
            arr = save_dict[key]
            if passthrough:
                # Float pass-through: keep as float32, no shuffle needed (zstd handles redundancy).
                save_dict[f"{key}_dtype"] = np.array(
                    list("float32".encode("utf-8")), dtype=np.uint8
                )
            else:
                save_dict[key] = byte_shuffle(arr)
                save_dict[f"{key}_dtype"] = np.array(
                    list(str(arr.dtype).encode("utf-8")), dtype=np.uint8
                )

        if d > 0:
            save_dict["sh_norms"] = byte_shuffle(save_dict["sh_norms"])

        save_dict["delta_coded"] = np.uint8(1) if (not (pos_bits >= 32) and pos_bits <= 16) else np.uint8(0)
        save_dict["byte_shuffled"] = np.uint8(1)
        save_dict["entropy"] = np.array(list(b"zstd"), dtype=np.uint8)
        save_zstd(output_path, save_dict, compression_level=compression_level)
    else:
        np.savez_compressed(output_path, **save_dict)

    elapsed = time.perf_counter() - t0
    compressed_size = os.path.getsize(output_path)

    return {
        "n_gaussians": N,
        "n_original": n_original,
        "compression_time_s": elapsed,
        "compressed_size_bytes": compressed_size,
        "original_size_bytes": original_size,
        "compression_ratio": original_size / compressed_size if compressed_size > 0 else 0.0,
        "sh_d": d,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
