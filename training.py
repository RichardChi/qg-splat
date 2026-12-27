"""Train a single split-specific model following the MSv2 18k protocol."""
import json
import random
import time
from random import randint
from types import SimpleNamespace

import numpy as np
import torch
from fused_ssim import fused_ssim
from tqdm import tqdm

from gaussian_renderer import render_imp, render_simp, render_depth
from scene import GaussianModel, Scene
from utils.loss_utils import l1_loss


def train(options, out):
    args = opt = SimpleNamespace(**options)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    start = time.perf_counter()
    gaussians = GaussianModel(sh_degree=0)
    scene = Scene(args, gaussians)
    gaussians.training_setup(opt)
    torch.cuda.synchronize()
    loop_start = time.perf_counter()
    background = torch.zeros(3, dtype=torch.float32, device="cuda")
    viewpoint_stack = None
    ema_loss_for_log = torch.zeros((), device="cuda")
    progress_bar = tqdm(total=opt.iterations, desc="Training")
    mask_blur = torch.zeros(gaussians._xyz.shape[0], dtype=torch.bool, device="cuda")
    gaussians.init_culling(len(scene.getTrainCameras()))

    for iteration in range(1, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0 and iteration>args.simp_iteration1:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras_warn_up(iteration, args.warn_until_iter, scale=1.0, scale2=2.0).copy()

        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        render_pkg = render_imp(viewpoint_cam, gaussians, pipe, background, culling=gaussians._culling[:,viewpoint_cam.uid])

        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        loss.backward()

        with torch.no_grad():
            # Progress bar — EMA lives on-device; sync to host only at the
            # 10-iter logging cadence (progress text needs a Python float).
            ema_loss_for_log = 0.4 * loss.detach() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log.item():.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])

                if gaussians.culling_view_empty(viewpoint_cam.uid):
                    gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                else:
                    # normalize xy gradient after culling
                    gaussians.add_densification_stats_culling(viewspace_point_tensor, visibility_filter, gaussians.factor_culling)

                area_max = render_pkg["area_max"]
                mask_blur = torch.logical_or(mask_blur, area_max>(image.shape[1]*image.shape[2]/5000))

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 and iteration != args.depth_reinit_iter:

                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None

                    gaussians.densify_and_prune_mask(opt.densify_grad_threshold,
                                                    0.005, scene.cameras_extent,
                                                    size_threshold, mask_blur)
                    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')

                if iteration == args.depth_reinit_iter:

                    num_depth = gaussians._xyz.shape[0]*args.num_depth_factor

                    # interesction_preserving for better point cloud reconstruction result at the early stage, not affect rendering quality
                    gaussians.interesction_preserving(scene, render_simp, iteration, args, pipe, background)
                    pts, rgb = gaussians.depth_reinit(scene, render_depth, iteration, num_depth, args, pipe, background)

                    gaussians.reinitial_pts(pts, rgb)

                    gaussians.training_setup(opt)
                    gaussians.init_culling(len(scene.getTrainCameras()))
                    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')
                    torch.cuda.empty_cache()

                if iteration >= args.aggressive_clone_from_iter and iteration % args.aggressive_clone_interval == 0 and iteration!=args.depth_reinit_iter:
                    gaussians.culling_with_clone(scene, render_simp, iteration, args, pipe, background)
                    torch.cuda.empty_cache()
                    mask_blur = torch.zeros(gaussians._xyz.shape[0], device='cuda')

            if iteration == args.simp_iteration1:
                gaussians.culling_with_interesction_sampling(scene, render_simp, iteration, args, pipe, background)
                gaussians.max_sh_degree=args.sh_degree
                gaussians.extend_features_rest()

                gaussians.training_setup(opt)
                torch.cuda.empty_cache()


            if iteration == args.simp_iteration2:
                gaussians.culling_with_interesction_preserving(scene, render_simp, iteration, args, pipe, background)
                torch.cuda.empty_cache()

            if iteration == (args.simp_iteration2+opt.iterations)//2:
                gaussians.init_culling(len(scene.getTrainCameras()))


            # Optimizer step
            if iteration < opt.iterations:
                visible = radii>0
                # A2: low-frequency optimizer stepping after opt_step_interval_after
                # (FastGS baseline schedule). Gradients are still zeroed every iter.
                do_step = True
                after = getattr(opt, "opt_step_interval_after", opt.iterations)
                interval = getattr(opt, "opt_step_interval", 1)
                if iteration > after and interval > 1:
                    do_step = ((iteration - after) % interval == 0)
                if do_step:
                    gaussians.optimizer.step(visible, radii.shape[0])
                gaussians.optimizer.zero_grad(set_to_none = True)

    torch.cuda.synchronize()
    end = time.perf_counter()
    scene.save(opt.iterations)
    torch.cuda.synchronize()
    saved = time.perf_counter()
    stats = dict(load_s=loop_start-start, loop_s=end-loop_start, save_s=saved-end,
                 gaussians=len(gaussians.get_xyz), seed=args.seed)
    (out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
