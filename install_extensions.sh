#!/usr/bin/env bash
# Build the local CUDA sources with the active environment's PyTorch.
set -euo pipefail
cd "$(dirname "$0")"
python - <<'PY'
from torch.utils.cpp_extension import CUDA_HOME
from pathlib import Path
if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
    raise SystemExit("Set CUDA_HOME to the CUDA toolkit directory containing bin/nvcc.")
PY
export MAX_JOBS="${MAX_JOBS:-4}"
for module in simple-knn fused-ssim diff-gaussian-rasterization_ms \
              diff-gaussian-rasterization_msfast diff-gaussian-rasterization_msacc; do
    python -m pip install --no-build-isolation --no-deps --no-cache-dir "./submodules/$module"
done
python - <<'PY'
import torch, simple_knn._C, fused_ssim_cuda
import diff_gaussian_rasterization_ms._C
import diff_gaussian_rasterization_msfast._C
import diff_gaussian_rasterization_msacc._C
print("CUDA extensions loaded.")
PY
