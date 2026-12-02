"""A metre-space mask and a block inventory for bounded Open3D TSDF fusion."""

import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class TSDFRegion:
    def __init__(self, path):
        self.plan_sha256 = file_sha256(path)
        self.plan = plan = json.loads(Path(path).read_text())
        if plan["schema"] != "w2_b00_tsdf_plan_v1":
            raise ValueError("Invalid registered TSDF region schema")
        self.first = np.asarray(plan["first_block"], dtype=np.int64)
        self.last = np.asarray(plan["last_block"], dtype=np.int64)
        dimensions = self.last - self.first + 1
        self.voxel = float(plan["voxel_size_scene"])
        self.sdf = float(plan["sdf_trunc_scene"])
        self.depth = float(plan["depth_trunc_scene"])
        self.length = self.voxel * 16
        self.low = np.asarray(plan["minimum_m"], dtype=np.float64)
        self.high = np.asarray(plan["maximum_m"], dtype=np.float64)
        basis = np.asarray(plan["nht_from_court"], dtype=np.float64).reshape(4, 4)
        self.court_from_nht = np.linalg.inv(basis)
        if (
            self.voxel not in (0.004, 0.005) or self.sdf != 0.02
            or not np.isfinite(self.depth) or self.depth <= 0
            or not np.isfinite(basis).all() or not np.all(self.low < self.high)
            or dimensions.shape != (3,) or np.any(dimensions <= 0)
            or int(np.prod(dimensions)) != plan["block_bound"]
        ):
            raise ValueError("Invalid registered TSDF range or geometry")
        self.touched = np.zeros(tuple(dimensions), dtype=bool)

    def validate_inputs(self, captures, ply):
        for path, key in ((captures, "capture_images_sha256"), (ply, "static_ply_sha256")):
            if file_sha256(path) != self.plan[key]:
                raise ValueError(f"TSDF plan input changed: {path}")

    def mask_depth(self, z, fx, fy, cx, cy, world_to_camera):
        y = (np.arange(z.shape[0], dtype=np.float64)[:, None] - cy) / fy
        x = (np.arange(z.shape[1], dtype=np.float64)[None, :] - cx) / fx
        camera_to_court = self.court_from_nht @ np.linalg.inv(world_to_camera)
        valid = np.isfinite(z) & (z > 0) & (z <= self.depth)
        clean = np.where(valid, z, 0)
        for axis, (a, b, c, t) in enumerate(camera_to_court[:3]):
            component = (a * x + b * y + c) * clean + t
            valid &= (component >= self.low[axis]) & (component <= self.high[axis])
        return np.where(valid, clean, 0)

    def add_world_points(self, points):
        # Open3D visits the inclusive block span of each depth sample's band.
        lower = np.floor((points - self.sdf) / self.length).astype(np.int64)
        upper = np.floor((points + self.sdf) / self.length).astype(np.int64)
        if np.any(lower < self.first) or np.any(upper > self.last):
            raise ValueError("Masked depth would allocate a block outside the registered box")
        if np.any(upper - lower > 1):
            raise ValueError("TSDF band spans more than two blocks along an axis")
        lower -= self.first
        upper -= self.first
        for axes in product(*zip(lower.T, upper.T, strict=True)):
            self.touched[axes] = True

    @property
    def block_count(self):
        return int(np.count_nonzero(self.touched))
