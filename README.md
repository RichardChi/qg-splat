# Quality-Gated Minute-Scale 3D Gaussian Splatting with Near-Lossless Compression and Fast Rendering

Train an 18,000-iteration model from a COLMAP reconstruction, compress it, and evaluate both the original and decoded models. The pipeline uses Mini-Splatting 2 with two rank-based rules for cloning and simplification. The training settings depend on the dataset split. Rendering uses `msfast` by default.

## 1. Install

Use Linux, an NVIDIA GPU, a CUDA toolkit with `nvcc`, a compatible C++ compiler and Python 3.10. Run all commands from the directory containing `pipeline.py`. The CUDA extensions and GLM headers are included.

```bash
conda create -n qg-splat python=3.10 -y
conda activate qg-splat
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version

python -m pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
bash install_extensions.sh
```

Set `CUDA_HOME` to your toolkit location. Use `MAX_JOBS=2 bash install_extensions.sh` if compilation exhausts host memory. The `ms` extension supplies the sparse Adam optimizer even when `msfast` renders the scene. The first quality evaluation downloads VGG and LPIPS weights into the PyTorch cache.

## 2. Prepare a scene

Use undistorted COLMAP images and a sparse reconstruction with PINHOLE or SIMPLE_PINHOLE cameras. The scene root passed to `-s` contains the image folder and `sparse/0`. Keep the image names recorded in COLMAP.

```text
room/
├── images_2/
│   ├── ...
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

| Dataset split | `--split` | Default folder | Rank rules | Optimizer schedule |
|---|---|---|---|---|
| Mip-NeRF 360 indoor | `m360-indoor` | `images_2` | On | On |
| Mip-NeRF 360 outdoor | `m360-outdoor` | `images_4` | Off | Off |
| Tanks & Temples | `tandt` | `images` | Off | On |
| Deep Blending | `db` | `images` | On | Off |
| LERF indoor | `lerf` | `images` | On | On |

For custom data, choose a split and set `--images images` if needed. Use the benchmark folders for paper comparisons. The loader sorts views by image name, takes every eighth view starting at index 0 for testing, and uses the others for training. Images wider than 1,600 pixels are resized to that width.

## 3. Run a scene

Replace the scene path below. Choose a **new output directory outside the input scene** for every training run.

```bash
SCENE=/path/to/MipNeRF360/room
OUT=outputs/room/main/seed_01

python pipeline.py run -s "$SCENE" --split m360-indoor --seed 1 -o "$OUT" --save-images
```

`run` trains the model, compresses it, decodes the archive and evaluates image quality and FPS for both PLY files. Omit `--save-images` to skip writing PNGs. Training and the later stages run in separate processes.

| Output in `$OUT` | Contents |
|---|---|
| `config.json`, `training.json` | Resolved settings, seed, Gaussian count and separate loading, training-loop and saving times |
| `model.ply` | Uncompressed model |
| `model.tsv4` | Compressed archive |
| `decoded.ply` | Reconstructed PLY for direct rendering |
| `metrics_model.json`, `metrics_decoded.json` | Mean and per-view PSNR, SSIM and LPIPS (VGG) |
| `fps_model_msfast.json`, `fps_decoded_msfast.json` | Mean FPS and three individual measurements |
| `renders_model/`, `renders_decoded/` | Optional test-view PNGs in evaluation order |

The compression ratio is the size of `model.ply` divided by the size of `model.tsv4`. To render a compressed model, decode the archive first.

## 4. Run individual stages

Use this sequence as an alternative to `run`. For an existing run, execute only the required stages. Compression and decoding refuse to overwrite their outputs. Repeating evaluation replaces the corresponding metrics and optional renders.

```bash
SCENE=/path/to/tandt_db/tandt/truck
OUT=outputs/truck/main/seed_01

python pipeline.py train -s "$SCENE" --split tandt --seed 1 -o "$OUT"
python pipeline.py compress -o "$OUT"
python pipeline.py decode -o "$OUT"
python pipeline.py evaluate -o "$OUT" --save-images
python pipeline.py evaluate -o "$OUT" --decoded --save-images
python pipeline.py fps -o "$OUT"
python pipeline.py fps -o "$OUT" --decoded
```

Compression and decoding run on the CPU. To decode an archive on its own, place it at `$OUT/model.tsv4` and run `decode`. To evaluate a moved model, keep `config.json` with the PLY file and supply `--source /new/path/to/scene` to `evaluate` or `fps`.

Quality evaluation uses 8-bit RGB values for both the rendered and reference images. FPS is averaged over three synchronized passes through all test views after warming up on two views. Loading, decoding, image writing and metric computation are outside the FPS measurement.

## 5. Compare configurations

`--variant main` selects the split settings above (R). `baseline` disables the two rules and the optimizer schedule (B). `schedule` enables only the schedule (S). All three use the same renderer. For the indoor ablation, compare `schedule` and `main` at matching seeds.

```bash
SCENE=/path/to/MipNeRF360/room
for variant in baseline schedule main; do
    python pipeline.py run -s "$SCENE" --split m360-indoor --variant "$variant" \
        --seed 1 -o "outputs/ablation/room/$variant/seed_01"
done
```

To compare renderers, reuse a single trained model. Keep the GPU free of other workloads.

```bash
OUT=outputs/room/main/seed_01
for backend in ms msacc msfast; do
    python pipeline.py fps -o "$OUT" --backend "$backend"
done
```

### Reference means

- [13 benchmark scenes](references/benchmark_means.csv) lists the per-scene means for B, R and D(R), the decoded R model. Use seeds 1–15 and extend to 30 for room, kitchen, train and playroom. The five Mip-NeRF 360 outdoor scenes share B and R models. The `size_mib` column gives PLY size for B and R and archive size for D(R).
- [Four LERF scenes](references/lerf_means.csv) reports uncompressed B and R with seeds 1–15 and the fixed indoor configuration.
- Average over seeds within each scene, then weight scenes equally. Compare the unrounded scene-mean PSNR differences R − B and D(R) − B separately with −0.1 dB. The indoor ablation uses seeds 1–6. Single runs can differ from the reported means.

## Code and attribution

[Pipeline and split settings](pipeline.py) · [Training loop](training.py) · [Ranking rules](scene/gaussian_model.py) · [Rendering](gaussian_renderer/__init__.py) · [Compression](post_process/compress_ply.py) · [Quality and FPS](evaluation.py)

See the [Gaussian-Splatting license](LICENSE.md) and [third-party notices](THIRD_PARTY.md) for the applicable research-use conditions and upstream sources.

