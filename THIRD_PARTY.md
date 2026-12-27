# Sources and notices

This distribution retains the upstream notices in the source files. The following files and directories are covered by the applicable upstream terms.

- [Mini-Splatting 2](https://github.com/fatPeter/mini-splatting2) supplies the training and scene framework. See [the upstream Apache license](LICENSE-Mini-Splatting).
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [Taming 3DGS](https://github.com/humansensinglab/taming-3dgs) underpin the renderer, scene utilities and optimization code. The [Gaussian-Splatting license](LICENSE.md) includes non-commercial research and evaluation restrictions. The rasterizer directories retain their own license files.
- The rasterizer uses SnugBox and AccuTile from Speedy-Splat. The kernel source identifies the upstream revision. The optimization schedule and optional pixel-counting path draw on FastGS.
- CUDA sources use [GLM](submodules/glm/copying.txt) and [fused-ssim](submodules/fused-ssim/LICENSE). The simple-knn files retain their original notices.
- The compression module implements randomized rotation and coordinate quantization based on TurboQuant. It uses NumPy, SciPy and pyzstd.
- LPIPS evaluation uses the VGG network from torchvision and calibration weights from [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity). Datasets and pretrained weights are obtained separately.

Changes in this distribution include the rank-based training rules, split settings, rendering adaptations, compression preset, read-only scene loading, shared GLM headers and command-line pipeline. Preserve the original notices when redistributing the corresponding code.
