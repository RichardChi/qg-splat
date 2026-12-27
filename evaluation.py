"""Test-view fidelity and synchronized rendering throughput."""
import json
import time
from types import SimpleNamespace

import torch

from gaussian_renderer import MS_RASTERIZER, render_imp
from scene import GaussianModel
from scene.dataset_readers import readColmapSceneInfo
from utils.camera_utils import cameraList_from_camInfos


def quant8(image):
    """Round to the same 8-bit grid as saving and reading back a PNG."""
    return image.detach().mul(255).add_(0.5).clamp_(0, 255).byte().float().div_(255).unsqueeze(0)


def throughput(views, render):
    for view in views[:2]:
        render(view)
    rates = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for view in views:
            render(view)
        torch.cuda.synchronize()
        rates.append(len(views) / (time.perf_counter() - start))
    return {"fps": sum(rates) / len(rates), "passes_fps": rates}


def quality(views, render, images):
    from lpipsPyTorch import lpips
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    from torchvision.utils import save_image

    if images:
        images.mkdir(exist_ok=True)
    records = []
    for index, view in enumerate(views):
        rgb = render(view)["render"]
        pred, gt = quant8(rgb), quant8(view.original_image[:3])
        records.append({
            "view": view.image_name,
            "PSNR": psnr(pred, gt).item(),
            "SSIM": ssim(pred, gt).item(),
            "LPIPS": lpips(pred, gt, net_type="vgg").item(),
        })
        if images:
            save_image(rgb, images / f"{index:05d}.png")
    means = {key: torch.tensor([r[key] for r in records]).mean().item()
             for key in ("PSNR", "SSIM", "LPIPS")}
    return {**means, "per_view": records}


@torch.no_grad()
def evaluate(cfg, ply, task, save_images):
    if not ply.is_file():
        raise SystemExit(f"Missing model: {ply}")
    args = SimpleNamespace(**cfg)
    scene = readColmapSceneInfo(args.source_path, args.images, True)
    views = cameraList_from_camInfos(scene.test_cameras, 1.0, args)
    if not views:
        raise SystemExit("No test views in this scene.")
    model = GaussianModel(args.sh_degree)
    model.load_ply(str(ply))
    pipe = SimpleNamespace(debug=False, convert_SHs_python=False, compute_cov3D_python=False)
    bg = torch.zeros(3, device="cuda")

    def render(view):
        return render_imp(view, model, pipe, bg)

    if task == "fps":
        stats = throughput(views, render)
        name = f"fps_{ply.stem}_{MS_RASTERIZER}.json"
    else:
        folder = ply.parent / f"renders_{ply.stem}" if save_images else None
        stats = quality(views, render, folder)
        name = f"metrics_{ply.stem}.json"
    stats.update(views=len(views), backend=MS_RASTERIZER, model=ply.name,
                 seed=args.seed, variant=args.variant, split=args.split)
    (ply.parent / name).write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "per_view"}, indent=2))

