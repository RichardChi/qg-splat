"""Entropy coding utilities for TurboSplat compression.

Provides:
    - Morton / Z-order curve sorting of Gaussians by position
    - Sub-byte bit-packing of quantisation indices (2/3/4 bits)
    - Byte-shuffle (a la HDF5/Blosc) for multi-byte types
    - Delta encoding for spatially-coherent integer arrays
    - zstd-based binary container with magic "TSv4"
"""

import struct
import numpy as np

try:
    import pyzstd
    _HAS_PYZSTD = True
except ImportError:
    pyzstd = None
    _HAS_PYZSTD = False


# ---------------------------------------------------------------------------
# 1. Morton code (Z-order curve) sorting
# ---------------------------------------------------------------------------

def _expand_bits(v):
    """Expand 21-bit integers to 63 bits with 2 zero-bits between each."""
    v = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    v = (v | (v << np.uint64(32))) & np.uint64(0x1F00000000FFFF)
    v = (v | (v << np.uint64(16))) & np.uint64(0x1F0000FF0000FF)
    v = (v | (v << np.uint64(8)))  & np.uint64(0x100F00F00F00F00F)
    v = (v | (v << np.uint64(4)))  & np.uint64(0x10C30C30C30C30C3)
    v = (v | (v << np.uint64(2)))  & np.uint64(0x1249249249249249)
    return v


def morton_encode_3d(x, y, z):
    """Encode 3D integer coordinates (in [0, 2^21-1]) to 63-bit Morton codes."""
    return (_expand_bits(x)
            | (_expand_bits(y) << np.uint64(1))
            | (_expand_bits(z) << np.uint64(2)))


def morton_sort_gaussians(attrs):
    """Sort Gaussian attributes by Morton / Z-order curve of positions.

    Clusters spatially nearby Gaussians together in memory, improving
    compressibility of every attribute array.
    """
    xyz = attrs["xyz"]
    bbox_min = xyz.min(axis=0)
    bbox_max = xyz.max(axis=0)
    bbox_size = np.maximum(bbox_max - bbox_min, 1e-6)
    grid = ((xyz - bbox_min) / bbox_size * (2**21 - 1)).astype(np.int64)
    grid = np.clip(grid, 0, 2**21 - 1)

    codes = morton_encode_3d(grid[:, 0], grid[:, 1], grid[:, 2])
    order = np.argsort(codes)

    return {key: val[order] for key, val in attrs.items()}


# ---------------------------------------------------------------------------
# 2. Sub-byte bit-packing
# ---------------------------------------------------------------------------

def pack_2bit(indices):
    flat = indices.flatten().astype(np.uint8)
    original_length = len(flat)
    pad = (4 - len(flat) % 4) % 4
    if pad > 0:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    packed = ((flat[0::4] << 6)
              | (flat[1::4] << 4)
              | (flat[2::4] << 2)
              | flat[3::4])
    return packed.astype(np.uint8), original_length


def unpack_2bit(packed, original_length):
    unpacked = np.empty(len(packed) * 4, dtype=np.uint8)
    unpacked[0::4] = (packed >> 6) & 0x3
    unpacked[1::4] = (packed >> 4) & 0x3
    unpacked[2::4] = (packed >> 2) & 0x3
    unpacked[3::4] = packed & 0x3
    return unpacked[:original_length]


def pack_3bit(indices):
    flat = indices.flatten().astype(np.uint8)
    original_length = len(flat)
    pad = (8 - len(flat) % 8) % 8
    if pad > 0:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    groups = flat.reshape(-1, 8).astype(np.uint32)
    packed24 = np.zeros((len(groups), 3), dtype=np.uint8)
    packed24[:, 0] = ((groups[:, 0] << 5)
                      | (groups[:, 1] << 2)
                      | (groups[:, 2] >> 1)).astype(np.uint8)
    packed24[:, 1] = (((groups[:, 2] & 1) << 7)
                      | (groups[:, 3] << 4)
                      | (groups[:, 4] << 1)
                      | (groups[:, 5] >> 2)).astype(np.uint8)
    packed24[:, 2] = (((groups[:, 5] & 3) << 6)
                      | (groups[:, 6] << 3)
                      | groups[:, 7]).astype(np.uint8)
    return packed24.flatten(), original_length


def unpack_3bit(packed, original_length):
    groups = packed.reshape(-1, 3).astype(np.uint32)
    unpacked = np.empty(len(groups) * 8, dtype=np.uint8)
    unpacked[0::8] = ((groups[:, 0] >> 5) & 0x7).astype(np.uint8)
    unpacked[1::8] = ((groups[:, 0] >> 2) & 0x7).astype(np.uint8)
    unpacked[2::8] = (((groups[:, 0] & 0x3) << 1) | ((groups[:, 1] >> 7) & 0x1)).astype(np.uint8)
    unpacked[3::8] = ((groups[:, 1] >> 4) & 0x7).astype(np.uint8)
    unpacked[4::8] = ((groups[:, 1] >> 1) & 0x7).astype(np.uint8)
    unpacked[5::8] = (((groups[:, 1] & 0x1) << 2) | ((groups[:, 2] >> 6) & 0x3)).astype(np.uint8)
    unpacked[6::8] = ((groups[:, 2] >> 3) & 0x7).astype(np.uint8)
    unpacked[7::8] = (groups[:, 2] & 0x7).astype(np.uint8)
    return unpacked[:original_length]


def pack_4bit(indices):
    flat = indices.flatten().astype(np.uint8)
    original_length = len(flat)
    pad = len(flat) % 2
    if pad:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])
    packed = (flat[0::2] << 4) | flat[1::2]
    return packed.astype(np.uint8), original_length


def unpack_4bit(packed, original_length):
    unpacked = np.empty(len(packed) * 2, dtype=np.uint8)
    unpacked[0::2] = (packed >> 4) & 0xF
    unpacked[1::2] = packed & 0xF
    return unpacked[:original_length]


def pack_indices(indices, bits):
    if bits == 2:
        return pack_2bit(indices)
    elif bits == 3:
        return pack_3bit(indices)
    elif bits == 4:
        return pack_4bit(indices)
    else:
        return indices.flatten().astype(np.uint8), len(indices.flatten())


def unpack_indices(packed, original_length, bits):
    if bits == 2:
        return unpack_2bit(packed, original_length)
    elif bits == 3:
        return unpack_3bit(packed, original_length)
    elif bits == 4:
        return unpack_4bit(packed, original_length)
    else:
        return packed[:original_length]


# ---------------------------------------------------------------------------
# 2b. Byte-shuffle filter
# ---------------------------------------------------------------------------

def byte_shuffle(arr):
    """Separate bytes of each element for better LZ compression."""
    arr = np.ascontiguousarray(arr)
    itemsize = arr.dtype.itemsize
    if itemsize <= 1:
        return np.asarray(arr).reshape(-1).astype(np.uint8)
    raw = arr.tobytes()
    nelem = len(raw) // itemsize
    bytes_arr = np.frombuffer(raw, dtype=np.uint8).reshape(nelem, itemsize)
    return bytes_arr.T.copy().flatten()


def byte_unshuffle(shuffled, dtype):
    """Reverse byte_shuffle. Accepts ndarray or bytes.

    byte_shuffle stores elements transposed: [low_0, low_1, ..., high_0, high_1, ...].
    byte_unshuffle reshapes that as (itemsize, nelem) and transposes back to
    (nelem, itemsize) = [low_0, high_0, low_1, high_1, ...].
    """
    itemsize = np.dtype(dtype).itemsize
    if isinstance(shuffled, (bytes, bytearray)):
        arr = np.frombuffer(shuffled, dtype=np.uint8)
    else:
        arr = np.asarray(shuffled, dtype=np.uint8)
    if itemsize <= 1:
        return arr.copy()
    nelem = len(arr) // itemsize
    bytes_arr = arr.reshape(itemsize, nelem).T.copy()  # (nelem, itemsize)
    return bytes_arr.flatten()


# ---------------------------------------------------------------------------
# 2c. Delta encoding for integer arrays
# ---------------------------------------------------------------------------

def delta_encode(arr):
    """Row-wise delta encoding (Morton-sorted locality makes deltas small)."""
    arr = np.ascontiguousarray(arr)
    arr32 = arr.astype(np.int32)
    deltas = np.empty_like(arr32, dtype=np.int16)
    deltas[0] = arr32[0].astype(np.int16)
    deltas[1:] = np.diff(arr32, axis=0).astype(np.int16)
    return deltas


def delta_decode(deltas, target_dtype=np.uint16):
    return np.cumsum(deltas.astype(np.int32), axis=0).astype(target_dtype)


# ---------------------------------------------------------------------------
# 3. zstd binary format (magic: TSv4)
# ---------------------------------------------------------------------------

def save_compressed(output_path, arrays_dict, compression_level=19):
    """Save dict of numpy arrays with zstd compression. Magic: 'TSv4'."""
    if not _HAS_PYZSTD:
        raise ImportError("pyzstd required for zstd backend: pip install pyzstd")

    with open(output_path, "wb") as f:
        f.write(b"TSv4")
        f.write(struct.pack("<I", len(arrays_dict)))

        for name, arr in arrays_dict.items():
            arr = np.ascontiguousarray(arr)
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            dtype_str = str(arr.dtype).encode("utf-8")
            f.write(struct.pack("<I", len(dtype_str)))
            f.write(dtype_str)
            f.write(struct.pack("<I", arr.ndim))
            for s in arr.shape:
                f.write(struct.pack("<Q", s))
            raw = arr.tobytes()
            compressed = pyzstd.compress(raw, level_or_option=compression_level)
            f.write(struct.pack("<I", len(compressed)))
            f.write(compressed)


def load_compressed(input_path):
    """Load arrays from custom zstd-compressed TSv4 format."""
    if not _HAS_PYZSTD:
        raise ImportError("pyzstd required for zstd backend: pip install pyzstd")

    arrays = {}
    with open(input_path, "rb") as f:
        magic = f.read(4)
        if magic != b"TSv4":
            raise ValueError(f"Bad magic: {magic!r} (expected b'TSv4')")
        n_arrays = struct.unpack("<I", f.read(4))[0]

        for _ in range(n_arrays):
            name_len = struct.unpack("<I", f.read(4))[0]
            name = f.read(name_len).decode("utf-8")
            dtype_len = struct.unpack("<I", f.read(4))[0]
            dtype_str = f.read(dtype_len).decode("utf-8")
            ndim = struct.unpack("<I", f.read(4))[0]
            shape = tuple(struct.unpack("<Q", f.read(8))[0] for _ in range(ndim))
            comp_len = struct.unpack("<I", f.read(4))[0]
            compressed = f.read(comp_len)
            raw = pyzstd.decompress(compressed)
            arrays[name] = np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape)

    return arrays
