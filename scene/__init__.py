#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#


import os
import random
from scene.gaussian_model import GaussianModel
from scene.dataset_readers import readColmapSceneInfo
from utils.camera_utils import cameraList_from_camInfos


class Scene:
    def __init__(self, args, gaussians, resolution_scales=(1, 2)):
        self.model_path = args.model_path
        self.gaussians = gaussians
        self.train_cameras = {}
        self.test_cameras = {}
        scene_info = readColmapSceneInfo(args.source_path, args.images, True)
        random.shuffle(scene_info.train_cameras)
        random.shuffle(scene_info.test_cameras)
        self.cameras_extent = scene_info.nerf_normalization["radius"]
        for scale in resolution_scales:
            self.train_cameras[scale] = cameraList_from_camInfos(scene_info.train_cameras, scale, args)
            self.test_cameras[scale] = cameraList_from_camInfos(scene_info.test_cameras, scale, args)
        self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

    def save(self, iteration):
        self.gaussians.save_ply(os.path.join(self.model_path, "model.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]

    def getTrainCameras_warn_up(self, iteration, warn_until_iter, scale=1.0, scale2=2.0):
        if iteration<=warn_until_iter:
            return self.train_cameras[scale2]
        else:
            return self.train_cameras[scale]
