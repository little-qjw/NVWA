"""V10 baseline followed by V12-style silhouette fitting with a pose anchor.

Stage 1 runs v10 unchanged. Stage 2 starts from that accepted solution and
optimizes all SMPL-X fitting parameters using the robust UV data term, the
three orthographic containment views, and a quadratic anchor to the v10 pose.
Unlike v12, pose changes are possible but explicitly penalized.
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.ndimage import (
    binary_closing, binary_dilation, binary_fill_holes, distance_transform_edt,
)

import smplx
import optimize_smplx_v10 as v10


# One fixed, reproducible configuration for batch processing.
RESOLUTION = 512
PADDING = 0.08
DILATION = 2
SILHOUETTE_MARGIN = 0.002
SILHOUETTE_WEIGHT = 100.0
BODY_POSE_ANCHOR_WEIGHT = 0.02
HAND_POSE_ANCHOR_WEIGHT = 0.02
GLOBAL_ORIENT_ANCHOR_WEIGHT = 0.02
BETA_REGULARIZATION_WEIGHT = 3.0e-4
REFINE_ITERATIONS = 120
REFINE_MAX_EVAL = 180


def parse_v14_options():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--render_three_views", action="store_true",
        help="Render v10/final front, side and top silhouette comparisons",
    )
    options, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return options


V14_OPTIONS = parse_v14_options()


def make_occupancy_view(vertices, axes):
    projected = np.asarray(vertices[:, axes], dtype=np.float64)
    lower = projected.min(axis=0)
    upper = projected.max(axis=0)
    extent = np.maximum(upper - lower, 1e-8)
    lower -= PADDING * extent
    upper += PADDING * extent
    extent = upper - lower
    pixels = np.rint(
        (projected - lower) / extent * (RESOLUTION - 1)
    ).astype(np.int64)
    pixels = np.clip(pixels, 0, RESOLUTION - 1)
    mask = np.zeros((RESOLUTION, RESOLUTION), dtype=bool)
    mask[pixels[:, 1], pixels[:, 0]] = True
    mask = binary_dilation(mask, iterations=DILATION)
    mask = binary_closing(mask, iterations=DILATION)
    mask = binary_fill_holes(mask)
    outside_pixels = distance_transform_edt(~mask).astype(np.float32)
    world_per_pixel = float(max(extent) / (RESOLUTION - 1))
    return {
        "axes": axes,
        "lower": lower.astype(np.float32),
        "upper": upper.astype(np.float32),
        "occupancy": mask,
        "outside_np": outside_pixels * world_per_pixel,
    }


def make_render_view(vertices, axes):
    """Build an aspect-preserving square camera for diagnostic rendering.

    The optimization grids retain their original v12 convention for exact
    compatibility. Rendering must instead use one shared world-units/pixel
    scale on both image axes, otherwise a narrow side view is stretched to the
    full image width and appears unnaturally flat.
    """
    projected = np.asarray(vertices[:, axes], dtype=np.float64)
    raw_lower = projected.min(axis=0)
    raw_upper = projected.max(axis=0)
    center = (raw_lower + raw_upper) * 0.5
    half_size = max(float((raw_upper - raw_lower).max()) * (0.5 + PADDING), 1e-8)
    lower = center - half_size
    upper = center + half_size
    pixels = np.rint(
        (projected - lower) / (upper - lower) * (RESOLUTION - 1)
    ).astype(np.int64)
    pixels = np.clip(pixels, 0, RESOLUTION - 1)
    mask = np.zeros((RESOLUTION, RESOLUTION), dtype=bool)
    mask[pixels[:, 1], pixels[:, 0]] = True
    mask = binary_dilation(mask, iterations=DILATION)
    mask = binary_closing(mask, iterations=DILATION)
    mask = binary_fill_holes(mask)
    return {
        "axes": axes,
        "lower": lower.astype(np.float32),
        "upper": upper.astype(np.float32),
        "occupancy": mask,
    }


def prepare_views(human_vertices, device, dtype):
    body_size = max(float(np.ptp(human_vertices, axis=0).max()), 1e-8)
    views = []
    for axes in ((0, 1), (2, 1), (0, 2)):
        view = make_occupancy_view(human_vertices, axes)
        views.append({
            **view,
            "lower_t": torch.as_tensor(view["lower"], device=device, dtype=dtype),
            "upper_t": torch.as_tensor(view["upper"], device=device, dtype=dtype),
            "field": torch.as_tensor(
                view["outside_np"] / body_size, device=device, dtype=dtype
            )[None, None],
        })
    return views


def sample_outside(vertices, view):
    projected = vertices[:, list(view["axes"])]
    grid = 2.0 * (
        (projected - view["lower_t"])
        / (view["upper_t"] - view["lower_t"]).clamp_min(1e-8)
    ) - 1.0
    return F.grid_sample(
        view["field"], grid.view(1, -1, 1, 2), mode="bilinear",
        padding_mode="border", align_corners=True,
    ).reshape(-1)


def rasterize_mesh(vertices, faces, view):
    import cv2

    projected = np.asarray(vertices, dtype=np.float32)[:, list(view["axes"])]
    xy = (
        (projected - view["lower"])
        / np.maximum(view["upper"] - view["lower"], 1e-8)
    ) * (RESOLUTION - 1)
    pixels = np.stack((xy[:, 0], RESOLUTION - 1 - xy[:, 1]), axis=1)
    triangles = np.rint(pixels[np.asarray(faces, dtype=np.int64)]).astype(np.int32)
    visible = ~(
        (triangles[:, :, 0] < 0).all(axis=1)
        | (triangles[:, :, 0] >= RESOLUTION).all(axis=1)
        | (triangles[:, :, 1] < 0).all(axis=1)
        | (triangles[:, :, 1] >= RESOLUTION).all(axis=1)
    )
    mask = np.zeros((RESOLUTION, RESOLUTION), dtype=np.uint8)
    for triangle in triangles[visible]:
        cv2.fillConvexPoly(mask, triangle, 255)
    return mask.astype(bool)


def make_overlay(human_mask, fitted_mask, title):
    import cv2
    from PIL import Image, ImageDraw

    overlap = human_mask & fitted_mask
    image = np.full((RESOLUTION, RESOLUTION, 3), 248, dtype=np.uint8)
    image[human_mask & ~fitted_mask] = (80, 145, 235)
    image[overlap] = (80, 190, 115)
    image[fitted_mask & ~human_mask] = (235, 65, 65)
    human_edge = human_mask ^ cv2.erode(
        human_mask.astype(np.uint8), None
    ).astype(bool)
    fitted_edge = fitted_mask ^ cv2.erode(
        fitted_mask.astype(np.uint8), None
    ).astype(bool)
    image[human_edge] = (25, 80, 180)
    image[fitted_edge] = (150, 20, 20)
    panel = Image.fromarray(image)
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, 230, 25), fill=(255, 255, 255))
    draw.text((7, 6), title, fill=(0, 0, 0))
    return panel


def render_three_view_comparison(args):
    if not V14_OPTIONS.render_three_views:
        return
    from PIL import Image, ImageDraw

    human_np, _, _ = v10.load_mesh_with_uv_colors(args.human_mesh)
    views = [make_render_view(human_np, axes) for axes in ((0, 1), (2, 1), (0, 2))]
    stages = (
        ("v10", os.path.join(args.output_dir, "optimized_smplx_v10_baseline.obj")),
        ("v14", os.path.join(args.output_dir, "optimized_smplx.obj")),
    )
    view_names = ("front_xy", "side_zy", "top_xz")
    rows = []
    for stage_name, mesh_path in stages:
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        panels = []
        for view_name, view in zip(view_names, views):
            human_mask = np.flipud(view["occupancy"])
            fitted_mask = rasterize_mesh(mesh.vertices, mesh.faces, view)
            panel = make_overlay(human_mask, fitted_mask, f"{stage_name}  {view_name}")
            panels.append(panel)
        rows.append(panels)

    footer = 42
    sheet = Image.new("RGB", (RESOLUTION * 3, RESOLUTION * 2 + footer), "white")
    for row, panels in enumerate(rows):
        for column, panel in enumerate(panels):
            sheet.paste(panel, (column * RESOLUTION, row * RESOLUTION))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (8, RESOLUTION * 2 + 13),
        "blue=input only    green=overlap    red=SMPL-X outside input",
        fill=(0, 0, 0),
    )
    path = os.path.join(args.output_dir, "render_v10_vs_v14_three_views.png")
    sheet.save(path)
    print(f"-> saved optional v10/v14 three-view rendering to {path}")


def theta_from_params(params, device):
    return torch.cat([
        torch.as_tensor(params[name], device=device, dtype=torch.float32).reshape(-1)
        for name in v10.PARAMETER_SHAPES
    ])


def build_robust_aggregate(args, baseline, model, device):
    human_np, human_faces, _ = v10.load_mesh_with_uv_colors(args.human_mesh)
    human = torch.as_tensor(human_np, device=device, dtype=torch.float32)
    correspondence = torch.as_tensor(
        baseline["correspondence"], device=device, dtype=torch.long
    )
    inliers = torch.as_tensor(
        baseline["inlier_mask"], device=device, dtype=torch.bool
    )
    weights = torch.ones(len(human), device=device)
    for key, value in (
        ("arm_mask", args.arm_loss_weight),
        ("leg_mask", args.leg_loss_weight),
        ("hands_feet_mask", args.hands_feet_loss_weight),
        ("face_mask", args.face_loss_weight),
    ):
        mask = torch.as_tensor(baseline[key], device=device, dtype=torch.bool)
        weights[mask] = torch.maximum(weights[mask], torch.tensor(value, device=device))
    seam = torch.as_tensor(
        baseline["uv_discontinuity_mask"], device=device, dtype=torch.bool
    )
    weights[seam] *= args.uv_seam_loss_weight
    aggregate = v10.aggregate_correspondences(
        human, correspondence, weights, inliers, len(model.v_template)
    )
    return human_np, human_faces, aggregate


def make_residual(model, fixed, aggregate, views, baseline_theta):
    indices = aggregate["indices"]
    means = aggregate["means"]
    sqrt_weights = aggregate["sqrt_weights"]
    baseline = v10.unpack_theta(baseline_theta)

    def residual(theta):
        params = v10.unpack_theta(theta)
        vertices = v10.forward_smplx(model, theta, fixed)
        pieces = [
            ((vertices[indices] - means) * sqrt_weights[:, None]).reshape(-1)
        ]

        silhouette_scale = math.sqrt(
            SILHOUETTE_WEIGHT / (len(views) * len(vertices))
        )
        for view in views:
            outside = sample_outside(vertices, view)
            pieces.append(
                F.relu(outside - SILHOUETTE_MARGIN) * silhouette_scale
            )

        # The essential difference from v12: the v10 pose is a soft prior.
        pieces.append(
            (params["global_orient"] - baseline["global_orient"]).reshape(-1)
            * math.sqrt(GLOBAL_ORIENT_ANCHOR_WEIGHT / 3)
        )
        pieces.append(
            (params["body_pose"] - baseline["body_pose"]).reshape(-1)
            * math.sqrt(BODY_POSE_ANCHOR_WEIGHT / 63)
        )
        pieces.append(
            (params["left_hand_pose"] - baseline["left_hand_pose"]).reshape(-1)
            * math.sqrt(HAND_POSE_ANCHOR_WEIGHT / 90)
        )
        pieces.append(
            (params["right_hand_pose"] - baseline["right_hand_pose"]).reshape(-1)
            * math.sqrt(HAND_POSE_ANCHOR_WEIGHT / 90)
        )
        # Preserve the shape prior used by the v10/v12 objective; without it,
        # silhouette fitting can explain clothing by extreme body coefficients.
        pieces.append(
            params["betas"].reshape(-1)
            * math.sqrt(BETA_REGULARIZATION_WEIGHT)
        )
        return torch.cat(pieces)

    return residual


def save_v14_report(output_dir, baseline_theta, final_theta, objective, evaluations):
    before = v10.unpack_theta(baseline_theta)
    after = v10.unpack_theta(final_theta)
    with open(os.path.join(output_dir, "v14_refinement.txt"), "w") as file:
        file.write("method: v10_baseline_plus_v12_silhouette_pose_anchor\n")
        file.write(f"silhouette_weight: {SILHOUETTE_WEIGHT:.9f}\n")
        file.write(f"body_pose_anchor_weight: {BODY_POSE_ANCHOR_WEIGHT:.9f}\n")
        file.write(f"hand_pose_anchor_weight: {HAND_POSE_ANCHOR_WEIGHT:.9f}\n")
        file.write(f"global_orient_anchor_weight: {GLOBAL_ORIENT_ANCHOR_WEIGHT:.9f}\n")
        file.write(f"beta_regularization_weight: {BETA_REGULARIZATION_WEIGHT:.9f}\n")
        file.write(f"evaluations: {evaluations}\n")
        file.write(f"final_refinement_objective: {objective:.9f}\n")
        for name in (
            "global_orient", "transl", "scale", "betas", "body_pose",
            "left_hand_pose", "right_hand_pose",
        ):
            change = torch.linalg.vector_norm(after[name] - before[name]).item()
            file.write(f"{name}_change: {change:.9f}\n")


def remove_unneeded_outputs(output_dir):
    for filename in (
        "stage1_coarse_adam.obj",
        "stage2_second_order.obj",
        "stage3_polish_adam.obj",
        "uv_seam_region.ply",
        "v14_refinement.txt",
    ):
        path = os.path.join(output_dir, filename)
        if os.path.isfile(path):
            os.remove(path)


def refine_from_v10(args):
    device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    params_path = os.path.join(args.output_dir, "optimized_params.pkl")
    with open(params_path, "rb") as file:
        baseline_params = pickle.load(file)
    baseline_theta = theta_from_params(baseline_params, device)

    model = smplx.create(
        model_path=args.smplx_model_dir, model_type="smplx", gender=args.gender,
        use_face_contour=False, num_betas=10, num_expression_coeffs=10,
        ext="npz", use_pca=False,
    ).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    fixed = {
        name: torch.as_tensor(
            baseline_params[name], device=device, dtype=torch.float32
        )
        for name in ("jaw_pose", "leye_pose", "reye_pose", "expression")
    }
    human_np, human_faces, aggregate = build_robust_aggregate(
        args, baseline_params, model, device
    )
    views = prepare_views(human_np, device, torch.float32)
    residual = make_residual(model, fixed, aggregate, views, baseline_theta)

    delta = torch.nn.Parameter(torch.zeros_like(baseline_theta))
    optimizer = torch.optim.LBFGS(
        [delta], lr=1.0, max_iter=REFINE_ITERATIONS,
        max_eval=REFINE_MAX_EVAL, history_size=50,
        line_search_fn="strong_wolfe",
    )
    evaluations = 0
    final_objective = float("nan")

    def closure():
        nonlocal evaluations, final_objective
        optimizer.zero_grad()
        value = torch.sum(residual(baseline_theta + delta).square())
        value.backward()
        evaluations += 1
        final_objective = float(value.detach())
        return value

    optimizer.step(closure)
    final_theta = (baseline_theta + delta).detach()
    final_theta[6].clamp_(0.05, 5.0)

    source_obj = os.path.join(args.output_dir, "optimized_smplx.obj")
    shutil.copy2(
        source_obj,
        os.path.join(args.output_dir, "optimized_smplx_v10_baseline.obj"),
    )
    shutil.copy2(
        params_path,
        os.path.join(args.output_dir, "optimized_params_v10_baseline.pkl"),
    )
    with torch.no_grad():
        vertices = v10.forward_smplx(model, final_theta, fixed).cpu().numpy()
    trimesh.Trimesh(vertices, model.faces, process=False).export(source_obj)

    output = dict(baseline_params)
    output.update(v10.params_for_v5(final_theta, fixed))
    output.update(
        optimizer="v14_v10_baseline_v12_silhouette_pose_anchor",
        v14_silhouette_weight=SILHOUETTE_WEIGHT,
        v14_body_pose_anchor_weight=BODY_POSE_ANCHOR_WEIGHT,
        v14_refinement_evaluations=evaluations,
        v14_refinement_objective=final_objective,
    )
    with open(params_path, "wb") as file:
        pickle.dump(output, file)
    pose_change = torch.linalg.vector_norm(
        final_theta[17:80] - baseline_theta[17:80]
    ).item()
    print(
        f"-> v14 refinement finished: evaluations={evaluations}, "
        f"objective={final_objective:.9f}, body_pose_change={pose_change:.6f}"
    )


if __name__ == "__main__":
    arguments = v10.parse_args()
    print("V14 stage 1/2: v10 baseline fitting")
    # V14 only needs the final v10 baseline, not v10's three intermediate OBJs.
    v10.export_stage_mesh = lambda *unused_args, **unused_kwargs: None
    v10.optimize(arguments)
    print("V14 stage 2/2: V12 silhouette fitting with v10 pose anchor")
    refine_from_v10(arguments)
    render_three_view_comparison(arguments)
    remove_unneeded_outputs(arguments.output_dir)


    # python data_toolkit/smplx_estimate/optimize_smplx_v11.py \
    #     --human_mesh outputs/example/example_uv.obj \
    #     --output_dir outputs/smplx/example \
    #     --enable_robust_fitting \
    #     --render_three_views
