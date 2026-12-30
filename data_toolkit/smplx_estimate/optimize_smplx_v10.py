"""Fast, full-precision SMPL-X fitting based on optimize_smplx_v5.py.

The input mesh may contain hundreds of thousands of vertices, but the UV
lookup maps every input vertex to one of only 10,475 SMPL-X vertices. For a
fixed inlier mask and fixed region weights, the v5 data term can be grouped
exactly:

    sum_i w_i ||V[c_i] - x_i||^2
      = sum_j W_j ||V[j] - mean_j||^2 + constant

where W_j is the sum of weights mapped to SMPL-X vertex j and mean_j is their
weighted 3D centroid. The omitted constant is independent of all optimized
parameters, so values, gradients, minima and Gauss-Newton curvature with
respect to SMPL-X parameters are unchanged.

V9 therefore uses no random correspondence sampling. It optimizes this exact
compressed v5 objective with:
  1. an exact compressed L-BFGS prefit on all correspondences;
  2. robust-mask estimation followed by L-BFGS or matrix-free LM/GN;
  3. optional exact compressed Adam stages for difficult inputs.
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from tqdm import tqdm

import smplx
from semantic_uv import prepare_uv
from optimize_smplx_v5 import (
    VPoser,
    find_correspondence_uv,
    identify_critical_regions,
    load_mesh_with_uv_colors,
    load_smplx_uv,
)


PARAMETER_SHAPES = OrderedDict(
    [
        ("global_orient", (1, 3)),
        ("transl", (1, 3)),
        ("scale", (1, 1)),
        ("betas", (1, 10)),
        ("body_pose", (1, 63)),
        ("left_hand_pose", (1, 45)),
        ("right_hand_pose", (1, 45)),
    ]
)


def unpack_theta(theta):
    values = {}
    offset = 0
    for name, shape in PARAMETER_SHAPES.items():
        count = int(np.prod(shape))
        values[name] = theta[offset : offset + count].view(shape)
        offset += count
    return values


def initial_theta(device):
    pieces = []
    for name, shape in PARAMETER_SHAPES.items():
        value = torch.zeros(shape, dtype=torch.float32, device=device)
        if name == "scale":
            value.fill_(1.0)
        pieces.append(value.reshape(-1))
    return torch.cat(pieces)


def forward_smplx(model, theta, fixed):
    """Use exactly the same translation-then-scale convention as v5."""
    params = unpack_theta(theta)
    output = model(
        global_orient=params["global_orient"],
        transl=params["transl"],
        betas=params["betas"],
        body_pose=params["body_pose"],
        left_hand_pose=params["left_hand_pose"],
        right_hand_pose=params["right_hand_pose"],
        jaw_pose=fixed["jaw_pose"],
        leye_pose=fixed["leye_pose"],
        reye_pose=fixed["reye_pose"],
        expression=fixed["expression"],
        return_verts=True,
    )
    return output.vertices[0] * params["scale"]


def regularization_weights(args, progress):
    if args.enable_robust_fitting:
        beta_weight = args.lambda_betas_init + progress * (
            args.lambda_betas_final - args.lambda_betas_init
        )
        vposer_weight = args.lambda_vposer_init + progress * (
            args.lambda_vposer_final - args.lambda_vposer_init
        )
    else:
        beta_weight = args.lambda_betas
        vposer_weight = args.lambda_vposer
    return beta_weight, vposer_weight


def load_anatomical_priors(args, model, device):
    """Load MANO statistics and canonical bone axes used by soft limits."""
    candidates = [
        Path(args.smplx_model_dir)
        / "smplx"
        / f"SMPLX_{args.gender.upper()}.npz",
        Path(args.smplx_model_dir)
        / "npz"
        / f"SMPLX_{args.gender.upper()}.npz",
    ]
    model_path = next((path for path in candidates if path.exists()), None)
    if model_path is None:
        raise FileNotFoundError(
            "Could not find the SMPL-X NPZ needed for MANO hand priors: "
            + ", ".join(str(path) for path in candidates)
        )

    data = np.load(model_path, allow_pickle=True)
    priors = {}
    for side, suffix in (("left", "l"), ("right", "r")):
        components = torch.as_tensor(
            data[f"hands_components{suffix}"],
            dtype=torch.float32,
            device=device,
        )
        # Rows are orthogonal PCA directions already scaled by the square
        # root of their eigenvalue. Dividing projections by row_norm^2
        # therefore recovers standardized MANO coefficients.
        component_norm2 = torch.sum(components * components, dim=1)
        min_variance = args.hand_pca_min_std**2
        priors[f"{side}_hand_components"] = components
        priors[f"{side}_hand_component_norm2"] = component_norm2.clamp_min(
            min_variance
        )
        priors[f"{side}_hand_mean"] = torch.as_tensor(
            data[f"hands_mean{suffix}"],
            dtype=torch.float32,
            device=device,
        )

    with torch.no_grad():
        rest_joints = torch.einsum(
            "jv,vc->jc", model.J_regressor, model.v_template
        )
        parents = model.parents.long()
        incoming_axes = torch.zeros_like(rest_joints)
        valid = parents >= 0
        incoming_axes[valid] = F.normalize(
            rest_joints[valid] - rest_joints[parents[valid]],
            dim=1,
            eps=1e-8,
        )
    priors["incoming_bone_axes"] = incoming_axes
    return priors


def smooth_limit(value, limit, sharpness):
    """Differentiable approximation of relu(abs(value) - limit)."""
    return F.softplus((torch.abs(value) - limit) * sharpness) / sharpness


def anatomical_prior_residuals(params, priors, args):
    """Return least-squares residuals for hands and hinge-like body joints."""
    pieces = []

    if args.lambda_hand_pca > 0:
        hand_coefficients = []
        component_count = max(1, min(args.hand_pca_components, 45))
        for side in ("left", "right"):
            pose = params[f"{side}_hand_pose"]
            components = priors[f"{side}_hand_components"][:component_count]
            norm2 = priors[f"{side}_hand_component_norm2"][:component_count]
            coefficients = torch.matmul(pose, components.T) / norm2
            hand_coefficients.append(coefficients.reshape(-1))
        coefficients = torch.cat(hand_coefficients)
        pieces.append(
            coefficients
            * np.sqrt(args.lambda_hand_pca / coefficients.numel())
        )

    if args.lambda_hand_angle_limits > 0:
        violations = []
        for side in ("left", "right"):
            # SMPL-X adds the MANO mean internally even when use_pca=False.
            full_pose = (
                params[f"{side}_hand_pose"].reshape(15, 3)
                + priors[f"{side}_hand_mean"].reshape(15, 3)
            )
            joint_angles = torch.linalg.vector_norm(full_pose, dim=1)
            violations.append(
                F.softplus(
                    (joint_angles - args.hand_joint_max_angle)
                    * args.limit_softness
                )
                / args.limit_softness
            )
        violations = torch.cat(violations)
        pieces.append(
            violations
            * np.sqrt(args.lambda_hand_angle_limits / violations.numel())
        )

    if args.lambda_body_joint_limits > 0:
        body_pose = params["body_pose"].reshape(21, 3)
        axes = priors["incoming_bone_axes"]
        violations = []
        # body_pose index, maximum twist, maximum total local rotation.
        # The indices follow the SMPL-X kinematic order:
        # knees 3/4, ankles 6/7, elbows 17/18, wrists 19/20.
        limits = (
            (3, args.knee_twist_limit, args.knee_angle_limit),
            (4, args.knee_twist_limit, args.knee_angle_limit),
            (6, args.ankle_twist_limit, args.ankle_angle_limit),
            (7, args.ankle_twist_limit, args.ankle_angle_limit),
            (17, args.elbow_twist_limit, args.elbow_angle_limit),
            (18, args.elbow_twist_limit, args.elbow_angle_limit),
            (19, args.wrist_twist_limit, args.wrist_angle_limit),
            (20, args.wrist_twist_limit, args.wrist_angle_limit),
        )
        for pose_index, twist_limit, angle_limit in limits:
            rotation = body_pose[pose_index]
            # body_pose index 0 corresponds to SMPL-X joint 1 because the
            # pelvis/global orientation is stored separately.
            twist = torch.dot(rotation, axes[pose_index + 1])
            angle = torch.linalg.vector_norm(rotation)
            violations.append(
                smooth_limit(twist, twist_limit, args.limit_softness)
            )
            violations.append(
                F.softplus(
                    (angle - angle_limit) * args.limit_softness
                )
                / args.limit_softness
            )
        violations = torch.stack(violations)
        pieces.append(
            violations
            * np.sqrt(args.lambda_body_joint_limits / violations.numel())
        )

    return pieces


def aggregate_correspondences(
    human_vertices,
    correspondence,
    vertex_weights,
    inlier_mask,
    num_smplx_vertices,
):
    """Compress v5's full weighted data term without approximation."""
    effective_weights = vertex_weights * inlier_mask.float()
    weight_sum = torch.zeros(
        num_smplx_vertices,
        dtype=human_vertices.dtype,
        device=human_vertices.device,
    )
    weighted_position_sum = torch.zeros(
        num_smplx_vertices,
        3,
        dtype=human_vertices.dtype,
        device=human_vertices.device,
    )
    weight_sum.scatter_add_(0, correspondence, effective_weights)
    weighted_position_sum.scatter_add_(
        0,
        correspondence[:, None].expand(-1, 3),
        human_vertices * effective_weights[:, None],
    )

    active = weight_sum > 0
    active_indices = torch.nonzero(active, as_tuple=False).flatten()
    total_weight = weight_sum.sum().clamp_min(1e-8)
    full_means = weighted_position_sum / weight_sum[:, None].clamp_min(1e-8)
    means = full_means[active]
    normalized_sqrt_weights = torch.sqrt(weight_sum[active] / total_weight)

    # This is useful only for reporting the exact v5 scalar data loss.
    centered = human_vertices - full_means[correspondence]
    constant = torch.sum(
        effective_weights * torch.sum(centered * centered, dim=1)
    ) / total_weight
    return {
        "indices": active_indices,
        "means": means,
        "sqrt_weights": normalized_sqrt_weights,
        "constant": constant.detach(),
        "total_weight": total_weight.detach(),
    }


def identify_limb_regions(model, correspondence, influence_threshold):
    """Map LBS-defined SMPL-X arm and leg regions onto human vertices."""
    # SMPL-X body joint indices.
    arm_joints = torch.tensor(
        [13, 14, 16, 17, 18, 19, 20, 21],
        dtype=torch.long,
        device=correspondence.device,
    )
    leg_joints = torch.tensor(
        [1, 2, 4, 5, 7, 8, 10, 11],
        dtype=torch.long,
        device=correspondence.device,
    )
    lbs_weights = model.lbs_weights.to(
        device=correspondence.device, dtype=torch.float32
    )
    arm_vertices = lbs_weights[:, arm_joints].sum(dim=1) >= influence_threshold
    leg_vertices = lbs_weights[:, leg_joints].sum(dim=1) >= influence_threshold
    return arm_vertices[correspondence], leg_vertices[correspondence]


def identify_uv_discontinuity_region(human_uv, human_faces, threshold, rings):
    """Find vertices near mesh edges whose endpoint UV colors jump abruptly."""
    faces = np.asarray(human_faces, dtype=np.int64)
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
        axis=0,
    )
    uv_jump = np.linalg.norm(
        human_uv[edges[:, 0]] - human_uv[edges[:, 1]], axis=1
    )
    discontinuous = edges[uv_jump >= threshold]
    mask = np.zeros(len(human_uv), dtype=bool)
    if len(discontinuous):
        mask[discontinuous.reshape(-1)] = True

    # Expand along target topology only, avoiding nearby unrelated surfaces.
    for _ in range(max(0, rings)):
        previous = mask.copy()
        touches = previous[edges[:, 0]] | previous[edges[:, 1]]
        mask[edges[touches].reshape(-1)] = True
        if np.array_equal(mask, previous):
            break
    return mask, int(len(discontinuous))


def make_residual_function(
    model,
    fixed,
    aggregate,
    vposer,
    lambda_betas,
    lambda_vposer,
    lambda_scale,
    anatomical_priors,
    args,
):
    indices = aggregate["indices"]
    means = aggregate["means"]
    sqrt_weights = aggregate["sqrt_weights"]

    def residual(theta):
        params = unpack_theta(theta)
        vertices = forward_smplx(model, theta, fixed)
        data_residual = (
            (vertices[indices] - means) * sqrt_weights[:, None]
        ).reshape(-1)
        pieces = [data_residual]

        if lambda_betas > 0:
            pieces.append(
                params["betas"].reshape(-1) * np.sqrt(lambda_betas)
            )
        if lambda_scale > 0:
            pieces.append(
                (params["scale"] - 1.0).reshape(-1)
                * np.sqrt(lambda_scale)
            )
        if lambda_vposer > 0 and vposer is not None:
            latent = vposer.encode(params["body_pose"])
            reconstructed = vposer.decode(latent)
            pieces.append(
                (params["body_pose"] - reconstructed).reshape(-1)
                * np.sqrt(lambda_vposer / params["body_pose"].numel())
            )
        pieces.extend(anatomical_prior_residuals(params, anatomical_priors, args))
        return torch.cat(pieces)

    return residual


def conjugate_gradient(matvec, rhs, max_iterations, tolerance):
    """Solve a positive-definite normal equation without forming its matrix."""
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    residual_norm2 = torch.dot(residual, residual)
    initial_norm = torch.sqrt(residual_norm2).clamp_min(1e-20)
    iterations_used = 0

    for iteration in range(max_iterations):
        product = matvec(direction)
        denominator = torch.dot(direction, product)
        if not torch.isfinite(denominator) or denominator <= 1e-20:
            break
        alpha = residual_norm2 / denominator
        solution = solution + alpha * direction
        residual = residual - alpha * product
        next_norm2 = torch.dot(residual, residual)
        iterations_used = iteration + 1
        if torch.sqrt(next_norm2) <= tolerance * initial_norm:
            break
        beta = next_norm2 / residual_norm2.clamp_min(1e-20)
        direction = residual + beta * direction
        residual_norm2 = next_norm2
    return solution, iterations_used


def valid_theta(theta):
    params = unpack_theta(theta)
    return bool(
        torch.isfinite(theta).all()
        and torch.all(params["scale"] > 0.05)
        and torch.all(params["scale"] < 5.0)
    )


def lm_gauss_newton_step(
    theta,
    residual_function,
    damping,
    cg_iterations,
    cg_tolerance,
    line_search_steps,
    max_step_norm,
    active_parameter_mask,
    parameter_scales,
):
    """One matrix-free LM/GN step using JVP, VJP and CG."""
    theta_graph = theta.detach().requires_grad_(True)
    residual = residual_function(theta_graph)
    objective = 0.5 * torch.dot(residual, residual)
    gradient = torch.autograd.grad(
        objective, theta_graph, retain_graph=True
    )[0]

    active_parameter_mask = active_parameter_mask.to(
        device=theta_graph.device, dtype=theta_graph.dtype
    )
    inactive_parameter_mask = 1.0 - active_parameter_mask
    parameter_scales = parameter_scales.to(
        device=theta_graph.device, dtype=theta_graph.dtype
    )
    active_scales = parameter_scales * active_parameter_mask
    # Solve in normalized coordinates z, with delta_theta = scale * delta_z.
    # This is essential because translation, shape and axis-angle pose
    # parameters have very different natural magnitudes.
    active_gradient = gradient * active_scales

    def normal_matvec(vector):
        theta_direction = vector * active_scales
        _, jacobian_vector = torch.autograd.functional.jvp(
            residual_function,
            (theta_graph,),
            (theta_direction,),
            create_graph=False,
            strict=False,
        )
        jtj_vector = torch.autograd.grad(
            residual,
            theta_graph,
            grad_outputs=jacobian_vector.detach(),
            retain_graph=True,
        )[0]
        # The identity on inactive parameters keeps the CG system positive
        # definite while guaranteeing a zero update there.
        return (
            (jtj_vector * active_scales + damping * vector)
            * active_parameter_mask
            + vector * inactive_parameter_mask
        )

    normalized_delta, cg_used = conjugate_gradient(
        normal_matvec,
        -active_gradient.detach(),
        max_iterations=cg_iterations,
        tolerance=cg_tolerance,
    )
    delta = normalized_delta * active_scales
    raw_step_norm = torch.linalg.vector_norm(delta)
    if max_step_norm > 0 and raw_step_norm > max_step_norm:
        delta = delta * (max_step_norm / raw_step_norm)

    accepted = False
    selected_theta = theta.detach()
    selected_objective = objective.detach()
    selected_scale = 0.0
    step_scale = 1.0
    with torch.no_grad():
        for _ in range(line_search_steps):
            candidate = theta.detach() + step_scale * delta
            if valid_theta(candidate):
                candidate_residual = residual_function(candidate)
                candidate_objective = 0.5 * torch.dot(
                    candidate_residual, candidate_residual
                )
                if (
                    torch.isfinite(candidate_objective)
                    and candidate_objective < selected_objective
                ):
                    selected_theta = candidate
                    selected_objective = candidate_objective
                    selected_scale = step_scale
                    accepted = True
                    break
            step_scale *= 0.5

    return {
        "theta": selected_theta,
        "old_objective": float(objective.detach()),
        "objective": float(selected_objective),
        "gradient_norm": float(
            torch.linalg.vector_norm(active_gradient).detach()
        ),
        "raw_step_norm": float(raw_step_norm.detach()),
        "step_norm": float(torch.linalg.vector_norm(delta).detach()),
        "step_scale": selected_scale,
        "cg_iterations": cg_used,
        "accepted": accepted,
    }


def update_robust_mask(
    model,
    theta,
    fixed,
    human_vertices,
    correspondence,
    critical_mask,
    percentile,
):
    """Use the exact same percentile rule as v5."""
    with torch.no_grad():
        vertices = forward_smplx(model, theta, fixed)
        errors = torch.sum(
            (human_vertices - vertices[correspondence]) ** 2, dim=1
        )
        noncritical_errors = errors[~critical_mask]
        if noncritical_errors.numel() == 0:
            return torch.ones_like(critical_mask), 0.0
        threshold = torch.quantile(
            noncritical_errors, percentile / 100.0
        )
        inlier_mask = critical_mask | (errors <= threshold)
    return inlier_mask, float(threshold)


def run_adam_stage(
    name,
    theta,
    iterations,
    learning_rate,
    model,
    fixed,
    aggregate,
    vposer,
    args,
    progress_start,
    progress_end,
):
    if iterations <= 0:
        return theta
    parameter = torch.nn.Parameter(theta.detach().clone())
    optimizer = torch.optim.Adam([parameter], lr=learning_rate)
    pbar = tqdm(range(iterations), desc=name)

    for iteration in pbar:
        fraction = iteration / max(iterations - 1, 1)
        progress = progress_start + fraction * (progress_end - progress_start)
        lambda_betas, lambda_vposer = regularization_weights(args, progress)
        residual_function = make_residual_function(
            model,
            fixed,
            aggregate,
            vposer,
            lambda_betas,
            lambda_vposer,
            args.lambda_scale,
            fixed["anatomical_priors"],
            args,
        )
        optimizer.zero_grad()
        residual = residual_function(parameter)
        loss_without_constant = torch.dot(residual, residual)
        loss_without_constant.backward()
        if args.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_([parameter], args.gradient_clip)
        optimizer.step()
        with torch.no_grad():
            parameter[6].clamp_(0.05, 5.0)

        if iteration % 10 == 0 or iteration == iterations - 1:
            exact_data = (
                torch.sum(
                    residual_function(parameter)[
                        : 3 * len(aggregate["indices"])
                    ]
                    ** 2
                )
                + aggregate["constant"]
            )
            pbar.set_description(
                f"{name} data={exact_data.item():.6f} "
                f"scale={unpack_theta(parameter)['scale'].item():.4f}"
            )
    return parameter.detach()


def run_lbfgs_stage(
    theta,
    model,
    fixed,
    aggregate,
    vposer,
    args,
    stage_name="L-BFGS",
    active_mask=None,
    parameter_scales=None,
    max_iterations=None,
    max_evaluations=None,
):
    """Limited-memory quasi-Newton on the exact compressed v5 objective."""
    max_iterations = (
        args.lbfgs_iterations if max_iterations is None else max_iterations
    )
    max_evaluations = (
        args.lbfgs_max_eval if max_evaluations is None else max_evaluations
    )
    if max_iterations <= 0:
        return theta, 0
    if active_mask is None:
        active_mask = torch.ones_like(theta)
    if parameter_scales is None:
        parameter_scales = torch.ones_like(theta)
    active_scales = (
        active_mask.to(theta) * parameter_scales.to(theta)
    )
    base_theta = theta.detach().clone()
    # Optimize a normalized delta. This is a bijective reparameterization on
    # active entries, so it changes conditioning but not the objective/minimum.
    normalized_delta = torch.nn.Parameter(torch.zeros_like(theta))
    lambda_betas, lambda_vposer = regularization_weights(
        args, args.second_order_progress
    )
    residual_function = make_residual_function(
        model,
        fixed,
        aggregate,
        vposer,
        lambda_betas,
        lambda_vposer,
        args.lambda_scale,
        fixed["anatomical_priors"],
        args,
    )
    optimizer = torch.optim.LBFGS(
        [normalized_delta],
        lr=args.lbfgs_lr,
        max_iter=max_iterations,
        max_eval=max_evaluations,
        tolerance_grad=args.lbfgs_tolerance_grad,
        tolerance_change=args.lbfgs_tolerance_change,
        history_size=args.lbfgs_history_size,
        line_search_fn="strong_wolfe",
    )
    evaluations = 0
    latest_loss = float("nan")

    def closure():
        nonlocal evaluations, latest_loss
        optimizer.zero_grad()
        candidate_theta = base_theta + active_scales * normalized_delta
        residual = residual_function(candidate_theta)
        loss = torch.dot(residual, residual)
        loss.backward()
        evaluations += 1
        latest_loss = float(loss.detach())
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        result_theta = base_theta + active_scales * normalized_delta
        result_theta[6].clamp_(0.05, 5.0)
    print(
        f"-> {stage_name} finished: evaluations={evaluations}, "
        f"compressed_loss={latest_loss:.9f}"
    )
    return result_theta.detach(), evaluations


def params_for_v5(theta, fixed):
    params = unpack_theta(theta.detach())
    return {
        "global_orient": params["global_orient"].cpu().numpy(),
        "transl": params["transl"].cpu().numpy(),
        "scale": params["scale"].cpu().numpy(),
        "betas": params["betas"].cpu().numpy(),
        "body_pose": params["body_pose"].cpu().numpy(),
        "left_hand_pose": params["left_hand_pose"].cpu().numpy(),
        "right_hand_pose": params["right_hand_pose"].cpu().numpy(),
        "jaw_pose": fixed["jaw_pose"].cpu().numpy(),
        "leye_pose": fixed["leye_pose"].cpu().numpy(),
        "reye_pose": fixed["reye_pose"].cpu().numpy(),
        "expression": fixed["expression"].cpu().numpy(),
    }


def gn_active_parameter_mask(device, optimize_all=False):
    count = sum(int(np.prod(shape)) for shape in PARAMETER_SHAPES.values())
    if optimize_all:
        return torch.ones(count, dtype=torch.float32, device=device)
    mask = torch.zeros(count, dtype=torch.float32, device=device)
    # GN accelerates the well-observed global transform and 21-joint body
    # pose. Shape and 90 hand parameters remain on Adam's safer trajectory.
    mask[0:7] = 1.0
    mask[17:80] = 1.0
    return mask


def gn_parameter_scales(device, args):
    """Natural step scales used as a right preconditioner for GN."""
    scales = torch.ones(170, dtype=torch.float32, device=device)
    scales[0:3] = args.gn_global_scale
    scales[3:6] = args.gn_translation_scale
    scales[6:7] = args.gn_scale_scale
    scales[7:17] = args.gn_betas_scale
    scales[17:80] = args.gn_body_pose_scale
    scales[80:170] = args.gn_hand_pose_scale
    return scales


def lbfgs_parameter_scales(device, args):
    scales = torch.ones(170, dtype=torch.float32, device=device)
    scales[0:3] = args.lbfgs_global_scale
    scales[3:6] = args.lbfgs_translation_scale
    scales[6:7] = args.lbfgs_scale_scale
    scales[7:17] = args.lbfgs_betas_scale
    scales[17:80] = args.lbfgs_body_pose_scale
    scales[80:170] = args.lbfgs_hand_pose_scale
    return scales


def export_stage_mesh(path, model, theta, fixed):
    with torch.no_grad():
        vertices = forward_smplx(model, theta, fixed).cpu().numpy()
    trimesh.Trimesh(vertices, model.faces, process=False).export(path)


def optimize(args):
    total_start_time = time.perf_counter()
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; using CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    vposer = None
    if args.vposer_path:
        try:
            vposer = VPoser(args.vposer_path, device=str(device))
            for parameter in vposer.vposer_model.parameters():
                parameter.requires_grad_(False)
        except Exception as error:
            print(f"Warning: VPoser unavailable: {error}")

    human_np, human_faces, human_uv = load_mesh_with_uv_colors(args.human_mesh)
    smplx_uv = load_smplx_uv(args.smplx_uv)
    human_uv, support, uv_patch = prepare_uv(
        human_np, human_faces, human_uv, smplx_uv, args.smplx_model_dir, args.gender
    )
    if support is not None:
        args.enable_robust_fitting = True
    correspondence_np = find_correspondence_uv(human_uv, smplx_uv)
    human = torch.as_tensor(human_np, dtype=torch.float32, device=device)
    correspondence = torch.as_tensor(
        correspondence_np, dtype=torch.long, device=device
    )
    face_mask, hands_feet_mask, critical_mask = identify_critical_regions(
        human_uv, str(device)
    )
    uv_discontinuity_np, uv_discontinuous_edge_count = (
        identify_uv_discontinuity_region(
            human_uv,
            human_faces,
            args.uv_seam_threshold,
            args.uv_seam_rings,
        )
    )
    uv_discontinuity_mask = torch.as_tensor(
        uv_discontinuity_np, dtype=torch.bool, device=device
    )
    print(
        "-> UV discontinuity region: "
        f"edges={uv_discontinuous_edge_count}, "
        f"vertices={int(uv_discontinuity_mask.sum())}, "
        f"threshold={args.uv_seam_threshold:.4f}, "
        f"rings={args.uv_seam_rings}"
    )

    model = smplx.create(
        model_path=args.smplx_model_dir,
        model_type="smplx",
        gender=args.gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext="npz",
        use_pca=False,
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    arm_mask, leg_mask = identify_limb_regions(
        model, correspondence, args.limb_influence_threshold
    )
    print(
        "-> LBS limb regions: "
        f"arms={int(arm_mask.sum())}, legs={int(leg_mask.sum())}, "
        f"influence_threshold={args.limb_influence_threshold:.3f}"
    )

    anatomical_priors = load_anatomical_priors(args, model, device)
    fixed = {
        "jaw_pose": torch.zeros(1, 3, device=device),
        "leye_pose": torch.zeros(1, 3, device=device),
        "reye_pose": torch.zeros(1, 3, device=device),
        "expression": torch.zeros(1, 10, device=device),
        "anatomical_priors": anatomical_priors,
    }
    theta = initial_theta(device)
    vertex_weights = torch.ones(len(human), dtype=torch.float32, device=device)
    vertex_weights[arm_mask] = torch.maximum(
        vertex_weights[arm_mask],
        torch.as_tensor(args.arm_loss_weight, device=device),
    )
    vertex_weights[leg_mask] = torch.maximum(
        vertex_weights[leg_mask],
        torch.as_tensor(args.leg_loss_weight, device=device),
    )
    vertex_weights[hands_feet_mask] = torch.maximum(
        vertex_weights[hands_feet_mask],
        torch.as_tensor(args.hands_feet_loss_weight, device=device),
    )
    vertex_weights[face_mask] = torch.maximum(
        vertex_weights[face_mask],
        torch.as_tensor(args.face_loss_weight, device=device),
    )
    vertex_weights[uv_discontinuity_mask] *= args.uv_seam_loss_weight
    inlier_mask = torch.ones(len(human), dtype=torch.bool, device=device)
    if support is not None:
        valid = torch.as_tensor(~support["isolated"], device=device)
        trusted = torch.as_tensor(support["trusted"], device=device)
        inlier_mask = valid

    aggregate = aggregate_correspondences(
        human,
        correspondence,
        vertex_weights,
        inlier_mask,
        len(model.v_template),
    )
    print(
        f"-> exact correspondence compression: {len(human)} human vertices -> "
        f"{len(aggregate['indices'])} active SMPL-X vertices"
    )

    # Adam is retained as an opt-in escape hatch for difficult initial poses.
    # The fast default uses the overdetermined second-order problem directly.
    coarse_start_time = time.perf_counter()
    theta = run_adam_stage(
        "Coarse Adam",
        theta,
        args.coarse_iterations,
        args.coarse_lr,
        model,
        fixed,
        aggregate,
        vposer,
        args,
        0.0,
        args.coarse_progress_end,
    )

    prefit_evaluations = 0
    if args.enable_robust_fitting and args.prefit_lbfgs_iterations > 0:
        theta, prefit_evaluations = run_lbfgs_stage(
            theta,
            model,
            fixed,
            aggregate,
            vposer,
            args,
            stage_name="all-correspondence L-BFGS prefit",
            parameter_scales=lbfgs_parameter_scales(device, args),
            max_iterations=args.prefit_lbfgs_iterations,
            max_evaluations=args.prefit_lbfgs_max_eval,
        )
    coarse_seconds = time.perf_counter() - coarse_start_time
    export_stage_mesh(
        os.path.join(args.output_dir, "stage1_coarse_adam.obj"),
        model,
        theta,
        fixed,
    )

    if args.enable_robust_fitting:
        inlier_mask, threshold = update_robust_mask(
            model,
            theta,
            fixed,
            human,
            correspondence,
            critical_mask,
            args.outlier_percentile,
        )
        if support is not None:
            # The saved mask also governs the V11 silhouette refinement.
            inlier_mask = (inlier_mask | trusted) & valid
        print(
            f"-> robust mask after all-correspondence prefit: "
            f"{int(inlier_mask.sum())}/{len(inlier_mask)}, "
            f"threshold={threshold:.7f}"
        )
        aggregate = aggregate_correspondences(
            human,
            correspondence,
            vertex_weights,
            inlier_mask,
            len(model.v_template),
        )

    history = []
    if prefit_evaluations:
        history.append(
            {
                "method": "all_correspondence_lbfgs_prefit",
                "max_iterations": args.prefit_lbfgs_iterations,
                "function_evaluations": prefit_evaluations,
            }
        )
    second_order_start_time = time.perf_counter()
    if args.second_order == "lbfgs":
        print(
            f"-> L-BFGS: max_iter={args.lbfgs_iterations}, "
            f"history={args.lbfgs_history_size}, "
            f"{len(aggregate['indices'])} exact compressed constraints"
        )
        lbfgs_scales = lbfgs_parameter_scales(device, args)
        theta, evaluations = run_lbfgs_stage(
            theta,
            model,
            fixed,
            aggregate,
            vposer,
            args,
            stage_name="global L-BFGS",
            parameter_scales=lbfgs_scales,
        )
        history.append(
            {
                "method": "lbfgs",
                "max_iterations": args.lbfgs_iterations,
                "function_evaluations": evaluations,
            }
        )
        if args.hand_lbfgs_iterations > 0:
            hand_mask = torch.zeros_like(theta)
            # Refine the complete kinematic chains feeding both hands:
            # left/right collar, shoulder, elbow and wrist in body_pose.
            for body_joint_index in (12, 13, 15, 16, 17, 18, 19, 20):
                start = 17 + 3 * body_joint_index
                hand_mask[start : start + 3] = 1.0
            hand_mask[80:170] = 1.0
            theta, hand_evaluations = run_lbfgs_stage(
                theta,
                model,
                fixed,
                aggregate,
                vposer,
                args,
                stage_name="arm-chain-and-hand L-BFGS",
                active_mask=hand_mask,
                parameter_scales=lbfgs_scales,
                max_iterations=args.hand_lbfgs_iterations,
                max_evaluations=args.hand_lbfgs_max_eval,
            )
            history.append(
                {
                    "method": "arm_chain_hand_lbfgs",
                    "max_iterations": args.hand_lbfgs_iterations,
                    "function_evaluations": hand_evaluations,
                }
            )
    else:
        print(
            f"-> matrix-free LM/Gauss-Newton: {args.gn_iterations} iterations, "
            f"{len(aggregate['indices'])} exact compressed constraints, "
            f"{args.cg_iterations} CG steps"
        )
        damping = args.lm_damping
        active_parameter_mask = gn_active_parameter_mask(
            device, optimize_all=args.gn_optimize_all
        )
        parameter_scales = gn_parameter_scales(device, args)
        for iteration in range(args.gn_iterations):
            fraction = iteration / max(args.gn_iterations - 1, 1)
            progress = args.coarse_progress_end + fraction * (
                args.gn_progress_end - args.coarse_progress_end
            )
            lambda_betas, lambda_vposer = regularization_weights(args, progress)
            residual_function = make_residual_function(
                model,
                fixed,
                aggregate,
                vposer,
                lambda_betas,
                lambda_vposer,
                args.lambda_scale,
                fixed["anatomical_priors"],
                args,
            )
            result = lm_gauss_newton_step(
                theta,
                residual_function,
                damping,
                args.cg_iterations,
                args.cg_tolerance,
                args.line_search_steps,
                args.max_gn_step_norm,
                active_parameter_mask,
                parameter_scales,
            )
            if result["accepted"]:
                theta = result["theta"]
                damping = max(
                    damping * args.damping_decrease, args.min_damping
                )
            else:
                damping = min(
                    damping * args.damping_increase, args.max_damping
                )

            history_entry = {
                key: value for key, value in result.items() if key != "theta"
            }
            history_entry.update(
                method="lm_gn",
                iteration=iteration,
                damping=damping,
                inliers=int(inlier_mask.sum()),
            )
            history.append(history_entry)
            print(
                f"[GN {iteration + 1:02d}/{args.gn_iterations}] "
                f"loss={result['old_objective']:.6f}->{result['objective']:.6f}, "
                f"accepted={result['accepted']}, "
                f"alpha={result['step_scale']:.3f}, "
                f"|g|={result['gradient_norm']:.3e}, "
                f"|step|={result['step_norm']:.3e}, "
                f"CG={result['cg_iterations']}, damping={damping:.2e}"
            )
    second_order_seconds = time.perf_counter() - second_order_start_time
    export_stage_mesh(
        os.path.join(args.output_dir, "stage2_second_order.obj"),
        model,
        theta,
        fixed,
    )

    # Restore Adam's robust convergence near the solution. This stage uses the
    # exact full v5 data gradient, not a random sample.
    polish_start_time = time.perf_counter()
    theta = run_adam_stage(
        "Polish Adam",
        theta,
        args.polish_iterations,
        args.polish_lr,
        model,
        fixed,
        aggregate,
        vposer,
        args,
        args.gn_progress_end,
        1.0,
    )
    polish_seconds = time.perf_counter() - polish_start_time
    export_stage_mesh(
        os.path.join(args.output_dir, "stage3_polish_adam.obj"),
        model,
        theta,
        fixed,
    )

    with torch.no_grad():
        optimized_vertices = forward_smplx(model, theta, fixed)
        mapped = optimized_vertices[correspondence]
        squared_errors = torch.sum((human - mapped) ** 2, dim=1)
        exact_data_loss = torch.sum(
            squared_errors * vertex_weights * inlier_mask.float()
        ) / torch.sum(
            vertex_weights * inlier_mask.float()
        ).clamp_min(1e-8)
        distance_errors = torch.sqrt(squared_errors)
        final_params_torch = unpack_theta(theta)
        beta_reg = torch.sum(final_params_torch["betas"] ** 2)
        scale_reg = torch.sum((final_params_torch["scale"] - 1.0) ** 2)
        _, final_lambda_vposer = regularization_weights(args, 1.0)
        vposer_loss = torch.zeros((), device=device)
        if vposer is not None:
            latent = vposer.encode(final_params_torch["body_pose"])
            reconstructed = vposer.decode(latent)
            vposer_loss = torch.mean(
                (final_params_torch["body_pose"] - reconstructed) ** 2
            )
        anatomical_residuals = anatomical_prior_residuals(
            final_params_torch, anatomical_priors, args
        )
        anatomical_prior_loss = sum(
            (torch.sum(value * value) for value in anatomical_residuals),
            torch.zeros((), device=device),
        )

    trimesh.Trimesh(
        optimized_vertices.cpu().numpy(), model.faces, process=False
    ).export(os.path.join(args.output_dir, "optimized_smplx.obj"))

    optimizer_name = (
        f"exact_compressed_prefit_lbfgs_{args.second_order}"
        f"{'_adam_polish' if args.polish_iterations > 0 else ''}"
    )
    output_params = params_for_v5(theta, fixed)
    output_params.update(
        inlier_mask=inlier_mask.cpu().numpy(),
        face_mask=face_mask.cpu().numpy(),
        hands_feet_mask=hands_feet_mask.cpu().numpy(),
        arm_mask=arm_mask.cpu().numpy(),
        leg_mask=leg_mask.cpu().numpy(),
        uv_discontinuity_mask=uv_discontinuity_np,
        critical_mask=critical_mask.cpu().numpy(),
        correspondence=correspondence_np,
        semantic_uv_patch=uv_patch,
        per_vertex_errors=distance_errors.cpu().numpy(),
        optimizer=optimizer_name,
        optimizer_history=history,
        anatomical_prior_settings={
            "lambda_hand_pca": args.lambda_hand_pca,
            "hand_pca_components": args.hand_pca_components,
            "lambda_hand_angle_limits": args.lambda_hand_angle_limits,
            "hand_joint_max_angle": args.hand_joint_max_angle,
            "lambda_body_joint_limits": args.lambda_body_joint_limits,
            "hands_feet_loss_weight": args.hands_feet_loss_weight,
            "arm_loss_weight": args.arm_loss_weight,
            "leg_loss_weight": args.leg_loss_weight,
            "limb_influence_threshold": args.limb_influence_threshold,
            "uv_seam_threshold": args.uv_seam_threshold,
            "uv_seam_rings": args.uv_seam_rings,
            "uv_seam_loss_weight": args.uv_seam_loss_weight,
        },
    )
    with open(os.path.join(args.output_dir, "optimized_params.pkl"), "wb") as file:
        pickle.dump(output_params, file)

    colors = np.zeros((len(human_np), 4), dtype=np.uint8)
    inlier_np = inlier_mask.cpu().numpy()
    colors[inlier_np] = (0, 255, 0, 255)
    colors[~inlier_np] = (255, 0, 0, 255)
    trimesh.Trimesh(
        human_np,
        human_faces,
        vertex_colors=colors,
        process=False,
    ).export(os.path.join(args.output_dir, "region_visualization.ply"))

    seam_colors = np.full(
        (len(human_np), 4), (160, 160, 160, 255), dtype=np.uint8
    )
    seam_colors[uv_discontinuity_np] = (255, 0, 0, 255)
    trimesh.Trimesh(
        human_np,
        human_faces,
        vertex_colors=seam_colors,
        process=False,
    ).export(os.path.join(args.output_dir, "uv_seam_region.ply"))

    final_lambda_betas, _ = regularization_weights(args, 1.0)
    total_loss = (
        exact_data_loss
        + final_lambda_betas * beta_reg
        + final_lambda_vposer * vposer_loss
        + args.lambda_scale * scale_reg
        + anatomical_prior_loss
    )
    with open(os.path.join(args.output_dir, "final_result.txt"), "w") as file:
        file.write(f"optimizer: {optimizer_name}\n")
        file.write(
            f"compression: {len(human)}/{len(aggregate['indices'])}\n"
        )
        file.write(f"total_loss: {total_loss.item():.9f}\n")
        file.write(f"data_loss: {exact_data_loss.item():.9f}\n")
        file.write(f"beta_regularization: {beta_reg.item():.9f}\n")
        file.write(f"vposer_regularization: {vposer_loss.item():.9f}\n")
        file.write(
            f"anatomical_prior_weighted: "
            f"{anatomical_prior_loss.item():.9f}\n"
        )
        file.write(f"scale: {final_params_torch['scale'].item():.9f}\n")
        file.write(
            f"mean_vertex_error: {distance_errors.mean().item():.9f}\n"
        )
        file.write(
            f"median_vertex_error: {distance_errors.median().item():.9f}\n"
        )
        file.write(f"inliers: {int(inlier_mask.sum())}/{len(inlier_mask)}\n")
        file.write(f"coarse_seconds: {coarse_seconds:.3f}\n")
        file.write(f"second_order_seconds: {second_order_seconds:.3f}\n")
        file.write(f"polish_seconds: {polish_seconds:.3f}\n")
        file.write(
            f"total_seconds: {time.perf_counter() - total_start_time:.3f}\n"
        )
    print(
        "-> timing: "
        f"coarse={coarse_seconds:.1f}s, "
        f"second_order={second_order_seconds:.1f}s, "
        f"polish={polish_seconds:.1f}s"
    )
    print(f"-> saved anatomically regularized v10 results to {args.output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Anatomically regularized SMPL-X fitting using exact "
            "correspondence compression and second-order optimization"
        )
    )
    parser.add_argument("--human_mesh", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--smplx_model_dir",
        default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/models"),
    )
    parser.add_argument(
        "--smplx_uv",
        default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/models/smplx_uv.obj"),
    )
    parser.add_argument(
        "--vposer_path",
        default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/V02_05"),
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--gender", choices=("neutral", "male", "female"), default="neutral"
    )
    parser.add_argument("--seed", type=int, default=0)

    # Current v5 defaults.
    parser.add_argument("--lambda_betas", type=float, default=1e-3)
    parser.add_argument("--lambda_vposer", type=float, default=1e-2)
    parser.add_argument("--lambda_scale", type=float, default=0.0)
    parser.add_argument("--enable_robust_fitting", action="store_true")
    parser.add_argument("--outlier_percentile", type=float, default=90.0)
    parser.add_argument("--lambda_betas_init", type=float, default=1e-3)
    parser.add_argument("--lambda_betas_final", type=float, default=1e-4)
    parser.add_argument("--lambda_vposer_init", type=float, default=1e-1)
    parser.add_argument("--lambda_vposer_final", type=float, default=1e-2)
    parser.add_argument("--face_loss_weight", type=float, default=100.0)
    parser.add_argument(
        "--hands_feet_loss_weight",
        type=float,
        default=5.0,
        help=(
            "Data weight for hands and feet; prevents the anatomical prior "
            "from simply pinning weakly observed hands to the MANO mean"
        ),
    )
    parser.add_argument(
        "--arm_loss_weight",
        type=float,
        default=1.0,
        help="Data-term weight for LBS-defined collar/arm/wrist regions.",
    )
    parser.add_argument(
        "--leg_loss_weight",
        type=float,
        default=1.0,
        help="Data-term weight for LBS-defined hip/leg/ankle/foot regions.",
    )
    parser.add_argument(
        "--limb_influence_threshold",
        type=float,
        default=0.25,
        help=(
            "Minimum summed SMPL-X limb-joint skinning influence used to "
            "classify a correspondence as arm or leg."
        ),
    )
    parser.add_argument(
        "--uv_seam_threshold",
        type=float,
        default=0.05,
        help="Minimum endpoint UV-color jump for a mesh edge to be a seam.",
    )
    parser.add_argument(
        "--uv_seam_rings",
        type=int,
        default=2,
        help="Number of target-mesh edge rings added around detected UV seams.",
    )
    parser.add_argument(
        "--uv_seam_loss_weight",
        type=float,
        default=0.25,
        help="Multiplicative data-loss weight for vertices near UV seams.",
    )

    # Anatomical pose priors. All are soft least-squares terms, so they remain
    # compatible with both L-BFGS and the LM/Gauss-Newton residual solver.
    parser.add_argument(
        "--lambda_hand_pca",
        type=float,
        default=1e-3,
        help="Weight of the MANO statistical hand-pose prior",
    ) #1e-5
    parser.add_argument(
        "--hand_pca_components",
        type=int,
        default=45,
        help="Number of MANO PCA directions used by the hand prior",
    )
    parser.add_argument(
        "--hand_pca_min_std",
        type=float,
        default=0.05,
        help="Floor for MANO PCA standard deviations, in radians",
    )
    parser.add_argument(
        "--lambda_hand_angle_limits",
        type=float,
        default=1e-2,
        help="Weight of the per-finger-joint maximum-angle barrier",
    ) #2e-3
    parser.add_argument(
        "--hand_joint_max_angle",
        type=float,
        default=1.75,
        help="Soft maximum total rotation for each finger joint, in radians",
    )
    parser.add_argument(
        "--lambda_body_joint_limits",
        type=float,
        default=1e-2,
        help="Weight of knee/ankle/elbow/wrist twist and angle limits",
    ) #1e-2/2e-3
    parser.add_argument("--knee_twist_limit", type=float, default=0.25)
    parser.add_argument("--knee_angle_limit", type=float, default=2.60)
    parser.add_argument("--ankle_twist_limit", type=float, default=0.35)
    parser.add_argument("--ankle_angle_limit", type=float, default=1.20)
    parser.add_argument("--elbow_twist_limit", type=float, default=0.35)
    parser.add_argument("--elbow_angle_limit", type=float, default=2.60)
    parser.add_argument("--wrist_twist_limit", type=float, default=0.70)
    parser.add_argument("--wrist_angle_limit", type=float, default=1.50)
    parser.add_argument(
        "--limit_softness",
        type=float,
        default=20.0,
        help="Sharpness of differentiable joint-limit barriers",
    )

    parser.add_argument(
        "--coarse_iterations",
        type=int,
        default=0,
        help="Optional Adam initialization for difficult initial poses",
    )
    parser.add_argument(
        "--coarse_lr", "--lr", dest="coarse_lr", type=float, default=1e-3
    )
    parser.add_argument("--coarse_progress_end", type=float, default=0.55)

    parser.add_argument(
        "--second_order",
        choices=("lbfgs", "gn"),
        default="lbfgs",
        help=(
            "L-BFGS is the fast default; 'gn' uses matrix-free LM/GN with "
            "JVP/VJP and is usually more expensive."
        ),
    )
    parser.add_argument("--second_order_progress", type=float, default=0.75)
    parser.add_argument("--prefit_lbfgs_iterations", type=int, default=120)
    parser.add_argument("--prefit_lbfgs_max_eval", type=int, default=180)
    parser.add_argument("--lbfgs_iterations", type=int, default=180)
    parser.add_argument("--lbfgs_max_eval", type=int, default=260)
    parser.add_argument("--lbfgs_lr", type=float, default=1.0)
    parser.add_argument("--lbfgs_history_size", type=int, default=50)
    parser.add_argument("--lbfgs_tolerance_grad", type=float, default=1e-7)
    parser.add_argument("--lbfgs_tolerance_change", type=float, default=1e-9)
    parser.add_argument("--lbfgs_global_scale", type=float, default=1.0)
    parser.add_argument("--lbfgs_translation_scale", type=float, default=1.0)
    parser.add_argument("--lbfgs_scale_scale", type=float, default=1.0)
    parser.add_argument("--lbfgs_betas_scale", type=float, default=1.0)
    parser.add_argument("--lbfgs_body_pose_scale", type=float, default=2.0)
    parser.add_argument("--lbfgs_hand_pose_scale", type=float, default=5.0)
    parser.add_argument("--hand_lbfgs_iterations", type=int, default=0)
    parser.add_argument("--hand_lbfgs_max_eval", type=int, default=150)

    parser.add_argument("--gn_iterations", type=int, default=6)
    parser.add_argument("--cg_iterations", type=int, default=16)
    parser.add_argument("--cg_tolerance", type=float, default=1e-3)
    parser.add_argument("--lm_damping", type=float, default=1e-1)
    parser.add_argument("--min_damping", type=float, default=1e-2)
    parser.add_argument("--max_damping", type=float, default=1e4)
    parser.add_argument("--damping_increase", type=float, default=10.0)
    parser.add_argument("--damping_decrease", type=float, default=0.7)
    parser.add_argument("--line_search_steps", type=int, default=6)
    parser.add_argument("--max_gn_step_norm", type=float, default=0.10)
    parser.add_argument(
        "--gn_optimize_all",
        action="store_true",
        help="Update all parameters in GN (this is already the default).",
    )
    parser.add_argument(
        "--gn_pose_only",
        action="store_false",
        dest="gn_optimize_all",
        help="Restrict GN to global transform and body pose.",
    )
    parser.set_defaults(gn_optimize_all=True)
    parser.add_argument("--gn_global_scale", type=float, default=0.1)
    parser.add_argument("--gn_translation_scale", type=float, default=0.1)
    parser.add_argument("--gn_scale_scale", type=float, default=0.1)
    parser.add_argument("--gn_betas_scale", type=float, default=0.5)
    parser.add_argument("--gn_body_pose_scale", type=float, default=1.0)
    parser.add_argument("--gn_hand_pose_scale", type=float, default=1.0)
    parser.add_argument("--gn_progress_end", type=float, default=0.75)

    parser.add_argument(
        "--polish_iterations",
        type=int,
        default=0,
        help="Optional first-order polish after the second-order solve",
    )
    parser.add_argument("--polish_lr", type=float, default=3e-4)
    parser.add_argument(
        "--gradient_clip",
        type=float,
        default=10.0,
        help="<=0 disables Adam gradient clipping",
    )
    return parser.parse_args()


if __name__ == "__main__":
    optimize(parse_args())

    # python data_toolkit/smplx_estimate/optimize_smplx_v10.py \
    #     --human_mesh outputs/example/example_uv.obj \
    #     --output_dir outputs/smplx/example \
    #     --enable_robust_fitting 
