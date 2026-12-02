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

import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from utils.mesh_utils import GaussianExtractor, to_cam_open3d, post_process_mesh
from utils.render_utils import generate_path, create_videos

import open3d as o3d
import json
from pathlib import Path
from utils.tsdf_region import TSDFRegion, file_sha256

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--skip_mesh", action="store_true")
    parser.add_argument("--stream_tsdf", action="store_true", help="Fuse each camera immediately in bounded mesh-only mode")
    parser.add_argument("--tsdf_plan", type=Path, help="Registered court-space TSDF region and input pins")
    parser.add_argument("--mesh_output", type=Path, help="New directory for registered mesh and receipt")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--render_path", action="store_true")
    parser.add_argument("--voxel_size", default=-1.0, type=float, help='Mesh: voxel size for TSDF')
    parser.add_argument("--depth_trunc", default=-1.0, type=float, help='Mesh: Max depth range for TSDF')
    parser.add_argument("--sdf_trunc", default=-1.0, type=float, help='Mesh: truncation value for TSDF')
    parser.add_argument("--num_cluster", default=50, type=int, help='Mesh: number of connected clusters to export')
    parser.add_argument("--unbounded", action="store_true", help='Mesh: using unbounded mode for meshing')
    parser.add_argument("--mesh_res", default=1024, type=int, help='Mesh: resolution for unbounded mesh extraction')
    args = get_combined_args(parser)
    if args.stream_tsdf and not (
        args.skip_train and args.skip_test and not args.render_path
        and not args.skip_mesh and not args.unbounded
    ):
        parser.error("--stream_tsdf requires bounded meshing with no image or path exports")
    if (args.tsdf_plan is None) != (args.mesh_output is None):
        parser.error("Provide --tsdf_plan and --mesh_output together")
    region = None
    if args.tsdf_plan is not None:
        if not args.stream_tsdf or args.iteration < 1:
            parser.error("Registered TSDF requires bounded streaming and a fixed iteration")
        region = TSDFRegion(args.tsdf_plan)
        region.validate_inputs(
            Path(args.source_path) / "sparse/0/images.txt",
            Path(args.model_path) / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply",
        )
    print("Rendering " + args.model_path)


    dataset, iteration, pipe = model.extract(args), args.iteration, pipeline.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    train_dir = os.path.join(args.model_path, 'train', "ours_{}".format(scene.loaded_iter))
    test_dir = os.path.join(args.model_path, 'test', "ours_{}".format(scene.loaded_iter))
    gaussExtractor = GaussianExtractor(gaussians, render, pipe, bg_color=bg_color)    
    
    if not args.skip_train:
        print("export training images ...")
        os.makedirs(train_dir, exist_ok=True)
        gaussExtractor.reconstruction(scene.getTrainCameras())
        gaussExtractor.export_image(train_dir)
        
    
    if (not args.skip_test) and (len(scene.getTestCameras()) > 0):
        print("export rendered testing images ...")
        os.makedirs(test_dir, exist_ok=True)
        gaussExtractor.reconstruction(scene.getTestCameras())
        gaussExtractor.export_image(test_dir)
    
    
    if args.render_path:
        print("render videos ...")
        traj_dir = os.path.join(args.model_path, 'traj', "ours_{}".format(scene.loaded_iter))
        os.makedirs(traj_dir, exist_ok=True)
        n_fames = 240
        cam_traj = generate_path(scene.getTrainCameras(), n_frames=n_fames)
        gaussExtractor.reconstruction(cam_traj)
        gaussExtractor.export_image(traj_dir)
        create_videos(base_dir=traj_dir,
                    input_dir=traj_dir, 
                    out_name='render_traj', 
                    num_frames=n_fames)

    if not args.skip_mesh:
        print("export mesh ...")
        mesh_dir = args.mesh_output if region is not None else Path(train_dir)
        mesh_dir.mkdir(parents=True, exist_ok=region is None)
        # set the active_sh to 0 to export only diffuse texture
        gaussExtractor.gaussians.active_sh_degree = 0
        train_cameras = scene.getTrainCameras()
        if region is not None and len(train_cameras) != region.plan["capture_count"]:
            raise ValueError("Camera count differs from the registered TSDF plan")
        if args.stream_tsdf:
            for camera in train_cameras:
                # Camera shape, projection and alpha mask are retained for fusion.
                camera.original_image = None
        gaussExtractor.reconstruction(train_cameras, cache_rgbd=not args.stream_tsdf)
        # extract the mesh and save
        if args.unbounded:
            name = 'fuse_unbounded.ply'
            mesh = gaussExtractor.extract_mesh_unbounded(resolution=args.mesh_res)
        else:
            name = 'fuse.ply'
            if region is None:
                depth_trunc = (gaussExtractor.radius * 2.0) if args.depth_trunc < 0  else args.depth_trunc
                voxel_size = (depth_trunc / args.mesh_res) if args.voxel_size < 0 else args.voxel_size
                sdf_trunc = 5.0 * voxel_size if args.sdf_trunc < 0 else args.sdf_trunc
            else:
                depth_trunc, voxel_size, sdf_trunc = region.depth, region.voxel, region.sdf
            mesh = gaussExtractor.extract_mesh_bounded(
                voxel_size=voxel_size, sdf_trunc=sdf_trunc, depth_trunc=depth_trunc,
                stream_rgbd=args.stream_tsdf, region=region,
            )
        
        if not o3d.io.write_triangle_mesh(str(mesh_dir / name), mesh):
            raise RuntimeError("Failed to write the extracted TSDF mesh")
        print("mesh saved at {}".format(mesh_dir / name))
        # post-process the mesh and save, saving the largest N clusters
        mesh_post = post_process_mesh(mesh, cluster_to_keep=args.num_cluster)
        post_path = mesh_dir / name.replace('.ply', '_post.ply')
        if not o3d.io.write_triangle_mesh(str(post_path), mesh_post):
            raise RuntimeError("Failed to write the post-processed TSDF mesh")
        print("mesh post processed saved at {}".format(post_path))
        if region is not None:
            if not len(mesh_post.triangles):
                raise RuntimeError("Registered TSDF mesh has no triangles")
            receipt = {
                "schema": "w2_b00_tsdf_result_v1",
                "plan_sha256": region.plan_sha256,
                "allocated_blocks": region.block_count,
                "mesh_path": post_path.name,
                "mesh_sha256": file_sha256(post_path),
                "mesh_bytes": post_path.stat().st_size,
                "vertices": len(mesh_post.vertices),
                "triangles": len(mesh_post.triangles),
            }
            pending = mesh_dir / ".receipt.json"
            pending.write_text(json.dumps(receipt, indent=2) + "\n")
            pending.replace(mesh_dir / "receipt.json")
