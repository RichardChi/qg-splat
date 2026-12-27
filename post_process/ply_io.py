"""PLY I/O utilities compatible with Mini-Splatting and standard 3DGS.

Reads/writes PLY files with the standard 3DGS attribute set
(x, y, z, nx, ny, nz, f_dc_*, f_rest_*, opacity, scale_*, rot_*),
plus any optional extra float32 fields (filter_3D, level, sk_max, sk_min).

Attributes are returned as a dict {name: ndarray} so the compressor
can treat them uniformly regardless of which extras exist.
"""

from typing import Dict, List
import os
import numpy as np
from plyfile import PlyData, PlyElement


# Attributes that hold "raw" Gaussian parameters (not just visual data).
# These are what we compress.
STANDARD_ATTRS = (
    "x", "y", "z",                # positions
    "f_dc_0", "f_dc_1", "f_dc_2", # SH DC coefficients (one per RGB channel)
    # f_rest_* — variable count, handled below
    "opacity",                    # pre-sigmoid
    "scale_0", "scale_1", "scale_2",  # log-space scales
    "rot_0", "rot_1", "rot_2", "rot_3",  # quaternion
)


def _list_rest_names(vertex, dc_count=3) -> List[str]:
    """List f_rest_N names in numerical order."""
    names = [p.name for p in vertex.properties if p.name.startswith("f_rest_")]
    return sorted(names, key=lambda x: int(x.split("_")[-1]))


def _list_scale_names(vertex) -> List[str]:
    names = [p.name for p in vertex.properties if p.name.startswith("scale_")]
    return sorted(names, key=lambda x: int(x.split("_")[-1]))


def _list_rot_names(vertex) -> List[str]:
    names = [p.name for p in vertex.properties if p.name.startswith("rot_")]
    return sorted(names, key=lambda x: int(x.split("_")[-1]))


def load_ply(path: str) -> Dict[str, np.ndarray]:
    """Load a 3DGS PLY file into a flat dict of float32 arrays.

    Returns:
        Dict with keys: x, y, z, f_dc_{0..2}, f_rest_{0..D-1},
        opacity, scale_{0..2}, rot_{0..3}, plus any extras (filter_3D,
        level, sk_max, sk_min, ...).

    Normals (nx, ny, nz) are dropped — they're always zeros in 3DGS PLYs.
    """
    plydata = PlyData.read(path)
    vertex = plydata.elements[0]
    N = vertex.count

    props = {p.name for p in vertex.properties}
    attrs: Dict[str, np.ndarray] = {}

    # xyz
    for c in ("x", "y", "z"):
        attrs[c] = np.asarray(vertex[c]).astype(np.float32)

    # SH DC
    for c in ("f_dc_0", "f_dc_1", "f_dc_2"):
        attrs[c] = np.asarray(vertex[c]).astype(np.float32)

    # SH rest (variable count)
    rest_names = _list_rest_names(vertex)
    if rest_names:
        rest = np.zeros((N, len(rest_names)), dtype=np.float32)
        for i, name in enumerate(rest_names):
            rest[:, i] = np.asarray(vertex[name])
        for i, name in enumerate(rest_names):
            attrs[name] = rest[:, i]

    # Opacity
    attrs["opacity"] = np.asarray(vertex["opacity"]).astype(np.float32)

    # Scales
    scale_names = _list_scale_names(vertex)
    scales = np.zeros((N, len(scale_names)), dtype=np.float32)
    for i, name in enumerate(scale_names):
        scales[:, i] = np.asarray(vertex[name])
    for i, name in enumerate(scale_names):
        attrs[name] = scales[:, i]

    # Rotations
    rot_names = _list_rot_names(vertex)
    rots = np.zeros((N, len(rot_names)), dtype=np.float32)
    for i, name in enumerate(rot_names):
        rots[:, i] = np.asarray(vertex[name])
    for i, name in enumerate(rot_names):
        attrs[name] = rots[:, i]

    # Carry through any extras (filter_3D, level, sk_max, sk_min, ...)
    consumed = {"x", "y", "z", "opacity"} | set(rest_names) | set(scale_names) | set(rot_names)
    for c in ("f_dc_0", "f_dc_1", "f_dc_2"):
        consumed.add(c)
    for name in sorted(props - consumed):
        attrs[name] = np.asarray(vertex[name]).astype(np.float32)

    return attrs


def save_ply(path: str, attrs: Dict[str, np.ndarray]) -> None:
    """Save attributes back to a PLY file in standard 3DGS layout.

    Args:
        path: Destination path.
        attrs: Dict of float32 arrays as returned by `load_ply`.
               Must contain x, y, z, f_dc_*, opacity, scale_*, rot_*.
               Any other keys are saved as additional float32 columns
               in alphabetical order.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    N = attrs["x"].shape[0]
    # verify all attributes have same N
    for k, v in attrs.items():
        if v.shape[0] != N:
            raise ValueError(f"Attribute {k!r} has {v.shape[0]} rows, expected {N}")

    # Build standard layout: x, y, z, nx, ny, nz (always zeros), f_dc_*, f_rest_*,
    # opacity, scale_*, rot_*, plus any extras.
    rest_names = sorted([k for k in attrs if k.startswith("f_rest_")],
                        key=lambda x: int(x.split("_")[-1]))
    scale_names = sorted([k for k in attrs if k.startswith("scale_")],
                         key=lambda x: int(x.split("_")[-1]))
    rot_names = sorted([k for k in attrs if k.startswith("rot_")],
                       key=lambda x: int(x.split("_")[-1]))

    prop_names = ["x", "y", "z", "nx", "ny", "nz"]
    for c in ("f_dc_0", "f_dc_1", "f_dc_2"):
        prop_names.append(c)
    for n in rest_names:
        prop_names.append(n)
    prop_names.append("opacity")
    for n in scale_names:
        prop_names.append(n)
    for n in rot_names:
        prop_names.append(n)

    consumed = set(prop_names)
    extras = sorted([k for k in attrs if k not in consumed])
    prop_names.extend(extras)

    dtype_full = [(name, "f4") for name in prop_names]
    elements = np.empty(N, dtype=dtype_full)

    # Fill columns
    for n in prop_names:
        if n in ("nx", "ny", "nz"):
            elements[n] = 0.0
        else:
            arr = attrs[n]
            if arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            elements[n] = arr.astype(np.float32)

    el = PlyElement.describe(elements, "vertex")
    PlyData([el]).write(path)


def get_standard_arrays(attrs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Group attributes into the named arrays the compressor expects.

    Returns:
        Dict with keys:
            xyz        (N, 3) float32 — positions
            sh_dc      (N, 3) float32 — SH DC coefficients
            sh_rest    (N, D) float32 — SH rest coefficients (variable D)
            opacity    (N, 1) float32 — pre-sigmoid opacity
            scales     (N, 3) float32 — log-space scales
            rotations  (N, 4) float32 — quaternions
            extras     dict of {name: ndarray} — everything else
    """
    xyz = np.stack([attrs["x"], attrs["y"], attrs["z"]], axis=1).astype(np.float32)
    sh_dc = np.stack([attrs["f_dc_0"], attrs["f_dc_1"], attrs["f_dc_2"]], axis=1).astype(np.float32)

    rest_names = sorted([k for k in attrs if k.startswith("f_rest_")],
                        key=lambda x: int(x.split("_")[-1]))
    if rest_names:
        sh_rest = np.stack([attrs[n] for n in rest_names], axis=1).astype(np.float32)
    else:
        sh_rest = np.zeros((xyz.shape[0], 0), dtype=np.float32)

    opacity = attrs["opacity"].reshape(-1, 1).astype(np.float32)
    scales = np.stack([attrs["scale_0"], attrs["scale_1"], attrs["scale_2"]], axis=1).astype(np.float32)
    rotations = np.stack([attrs["rot_0"], attrs["rot_1"], attrs["rot_2"], attrs["rot_3"]],
                          axis=1).astype(np.float32)

    consumed = {"x", "y", "z",
                "f_dc_0", "f_dc_1", "f_dc_2",
                "opacity",
                "scale_0", "scale_1", "scale_2",
                "rot_0", "rot_1", "rot_2", "rot_3"} | set(rest_names)
    extras = {k: v for k, v in attrs.items() if k not in consumed}

    return {
        "xyz": xyz,
        "sh_dc": sh_dc,
        "sh_rest": sh_rest,
        "opacity": opacity,
        "scales": scales,
        "rotations": rotations,
        "extras": extras,
    }


def standard_arrays_to_attrs(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Inverse of `get_standard_arrays` — unpack into flat attribute dict.

    Note: extras come through unchanged; their individual columns are
    flattened to (N,) for PLY storage.
    """
    out = {
        "x": arrays["xyz"][:, 0].astype(np.float32),
        "y": arrays["xyz"][:, 1].astype(np.float32),
        "z": arrays["xyz"][:, 2].astype(np.float32),
        "f_dc_0": arrays["sh_dc"][:, 0].astype(np.float32),
        "f_dc_1": arrays["sh_dc"][:, 1].astype(np.float32),
        "f_dc_2": arrays["sh_dc"][:, 2].astype(np.float32),
        "opacity": arrays["opacity"][:, 0].astype(np.float32),
        "scale_0": arrays["scales"][:, 0].astype(np.float32),
        "scale_1": arrays["scales"][:, 1].astype(np.float32),
        "scale_2": arrays["scales"][:, 2].astype(np.float32),
        "rot_0": arrays["rotations"][:, 0].astype(np.float32),
        "rot_1": arrays["rotations"][:, 1].astype(np.float32),
        "rot_2": arrays["rotations"][:, 2].astype(np.float32),
        "rot_3": arrays["rotations"][:, 3].astype(np.float32),
    }
    sh_rest = arrays["sh_rest"]
    for i in range(sh_rest.shape[1]):
        out[f"f_rest_{i}"] = sh_rest[:, i].astype(np.float32)
    # extras: keep them flat (N,) for PLY
    for name, arr in arrays.get("extras", {}).items():
        if arr.ndim == 2 and arr.shape[1] == 1:
            out[name] = arr[:, 0].astype(np.float32)
        else:
            out[name] = arr.astype(np.float32)
    return out
