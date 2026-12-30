import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import smplx
import torch
import trimesh
from scipy.spatial import cKDTree
from smplx.lbs import batch_rigid_transform, batch_rodrigues, vertices2joints


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMPLX_MODELS = PROJECT_ROOT / "pretrained/SMPLX-Params/models"


class ProjectConfig:
    def __init__(
        self,
        input_id,
        input_folder=".",
        output_folder=None,
        model_path=DEFAULT_SMPLX_MODELS,
    ):
        self.input_id = input_id
        self.input_folder = Path(input_folder)
        self.output_root = Path(output_folder) if output_folder else self.input_folder / "results" / f"{input_id}" 
        self.mesh_dir = self.output_root / "mesh"
        self.weights_dir = self.output_root / "weights"
        self.mesh_dir.mkdir(parents=True, exist_ok=True)
        self.weights_dir.mkdir(parents=True, exist_ok=True)

        self.model_path = Path(model_path)
        self.smplx_neutral_path = self.model_path / "smplx/SMPLX_NEUTRAL.npz"
        # self.params_path = self.input_folder / "gt_uv_smplx" / f"{input_id}" / "optimized_params.pkl"
        self.params_path = self.input_folder / "smplx_v10" / f"{input_id}" / "optimized_params.pkl"

        # self.default_uv_mesh_path = self.input_folder / "gt_uv_mesh" / f"{input_id}_uv.obj"
        self.default_uv_mesh_path = self.input_folder / "uv_mesh" / f"{input_id}.obj"
        self.default_color_mesh_path = self.input_folder / "color_mesh" / f"{input_id}.obj"


class SMPLXEngine:
    def __init__(self, config, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.config = config
        if not config.model_path.is_dir():
            raise FileNotFoundError(
                "SMPL-X model directory does not exist: "
                f"{config.model_path}. Pass --model-path explicitly."
            )
        if not config.smplx_neutral_path.is_file():
            raise FileNotFoundError(
                "Missing neutral SMPL-X model: "
                f"{config.smplx_neutral_path}"
            )
        self.model = smplx.create(
            model_path=str(config.model_path),
            model_type="smplx",
            gender="neutral",
            use_pca=False,
        ).to(self.device)
        self.model.eval()

        smplx_data = np.load(config.smplx_neutral_path, allow_pickle=True)
        self.smplx_weights_np = smplx_data["weights"].astype(np.float32)
        self.smplx_weights = torch.from_numpy(self.smplx_weights_np).float().to(self.device)
        self.smplx_vt = smplx_data["vt"].astype(np.float32)
        self.smplx_ft = smplx_data["ft"].astype(np.int64)
        self.smplx_faces = smplx_data["f"].astype(np.int64)

    def to_tensor(self, data):
        if torch.is_tensor(data):
            return data.to(device=self.device, dtype=torch.float32)
        if isinstance(data, (np.ndarray, list, tuple, int, float, np.number)):
            return torch.as_tensor(data, dtype=torch.float32, device=self.device)
        raise TypeError(
            f"Expected a numeric pose value, got {type(data).__name__}"
        )

    def get_full_pose(self, params, use_hands=False):
        # v9/v10 parameter files also contain optimizer metadata, masks and
        # histories. Convert only fields used to reconstruct the SMPL-X body.
        required = (
            "global_orient",
            "body_pose",
            "jaw_pose",
            "leye_pose",
            "reye_pose",
        )
        optional = (
            "left_hand_pose",
            "right_hand_pose",
            "betas",
            "scale",
            "transl",
        )
        missing = [key for key in required if key not in params]
        if missing:
            raise KeyError(
                "optimized_params.pkl is missing required SMPL-X fields: "
                + ", ".join(missing)
            )
        p = {}
        for key in required + optional:
            if key in optional and params.get(key) is None:
                continue
            value = self.to_tensor(params[key])
            if key not in ("scale",) and value.ndim == 1:
                value = value.unsqueeze(0)
            p[key] = value
        hand_pose = (
            torch.cat([p["left_hand_pose"], p["right_hand_pose"]], dim=1)
            if use_hands
            else torch.zeros((1, 90), device=self.device)
        )
        full_pose = torch.cat(
            [
                p["global_orient"],
                p["body_pose"],
                p["jaw_pose"],
                p["leye_pose"],
                p["reye_pose"],
                hand_pose,
            ],
            dim=1,
        ).reshape(1, 55, 3)
        scale = p.get("scale", torch.ones((1, 1), device=self.device))
        transl = p.get("transl", torch.zeros((1, 3), device=self.device))
        return full_pose, p.get("betas"), scale, transl

    def shaped_smplx_vertices(self, betas=None):
        v_template = self.model.v_template.unsqueeze(0)
        if betas is not None:
            return v_template + smplx.lbs.blend_shapes(betas[:, :10], self.model.shapedirs)
        return v_template

    def compute_lbs_matrices(self, full_pose, betas=None):
        v_shaped = self.shaped_smplx_vertices(betas)
        joints = vertices2joints(self.model.J_regressor, v_shaped)
        rot_mats = batch_rodrigues(full_pose.view(-1, 3)).view(1, -1, 3, 3)
        _, transforms = batch_rigid_transform(rot_mats, joints, self.model.parents)
        return transforms, joints

    def apply_lbs(self, vertices, weights, transforms, inverse=False):
        mixed = torch.matmul(weights.unsqueeze(0), transforms.view(1, 55, 16)).view(1, -1, 4, 4)
        if inverse:
            mixed = torch.linalg.pinv(mixed)

        vertices_h = torch.cat(
            [vertices, torch.ones(vertices.shape[0], 1, device=self.device)],
            dim=-1,
        )
        return torch.matmul(mixed[0], vertices_h.unsqueeze(-1))[:, :3, 0]

    def posed_smplx_vertices(self, full_pose, betas=None):
        transforms, _ = self.compute_lbs_matrices(full_pose, betas)
        return self.apply_lbs(self.shaped_smplx_vertices(betas)[0], self.smplx_weights, transforms)


def load_obj_with_vertex_uv_colors(path):
    vertices = []
    uv_colors = []
    faces = []

    with open(path, "r") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.strip().split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(parts) < 6:
                    raise ValueError(f"{path} has no vertex color UV on line: {line[:80]}")
                uv_colors.append([float(parts[4]), float(parts[5])])
            elif line.startswith("f "):
                ids = [int(part.split("/")[0]) - 1 for part in line.strip().split()[1:]]
                for i in range(1, len(ids) - 1):
                    faces.append([ids[0], ids[i], ids[i + 1]])

    vertices = np.asarray(vertices, dtype=np.float32)
    uv_colors = np.asarray(uv_colors, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if uv_colors.max(initial=0.0) > 1.0:
        uv_colors = uv_colors / 255.0
    return vertices, faces, np.clip(uv_colors, 0.0, 1.0)


def load_uv_mesh(path):
    path = Path(path)
    if path.suffix.lower() == ".obj":
        return load_obj_with_vertex_uv_colors(path)

    mesh = trimesh.load(str(path), process=False, force="mesh")
    colors = np.asarray(mesh.visual.vertex_colors)
    if colors.shape[0] != len(mesh.vertices) or colors.shape[1] < 2:
        raise ValueError(f"{path} does not contain per-vertex colors for UV lookup.")

    uv = colors[:, :2].astype(np.float32)
    if uv.max(initial=0.0) > 1.0:
        uv = uv / 255.0
    return (
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int64),
        np.clip(uv, 0.0, 1.0),
    )


def fitted_uv_values(vertices, values, params):
    patch = params.get("semantic_uv_patch")
    if patch is None:
        return values
    ids = patch["indices"]
    # OBJ coordinates are exported with six decimal places.
    if (len(vertices) != patch["count"] or
            not np.allclose(vertices[ids], patch["positions"], rtol=0, atol=1e-6)):
        raise ValueError("UV mesh vertex order or positions differ from the fitted mesh")
    uv = values.copy()
    uv[ids] = patch["values"].astype(np.float32) / 255.0
    print(f"-> Fitted semantic UV: {len(ids)} vertices")
    return uv


def load_color_mesh(path):
    mesh = trimesh.load(str(path), process=False, force="mesh")
    colors = np.asarray(mesh.visual.vertex_colors)
    if colors.shape[0] != len(mesh.vertices):
        colors = None
    return (
        np.asarray(mesh.vertices, dtype=np.float32),
        np.asarray(mesh.faces, dtype=np.int64),
        colors,
    )


def transfer_uv_to_color_vertices(uv_vertices, uv_values, color_vertices):
    if len(uv_vertices) == len(color_vertices):
        return uv_values

    print(
        "-> UV mesh and color mesh vertex counts differ; "
        f"transfer UV by 3D nearest neighbor: {len(uv_vertices)} -> {len(color_vertices)}"
    )
    tree = cKDTree(uv_vertices)
    distances, indices = tree.query(color_vertices, k=1)
    print(
        "-> UV transfer distance: "
        f"mean={distances.mean():.8f}, max={distances.max():.8f}"
    )
    return uv_values[indices]


def closest_points_on_uv_triangles(points, triangles):
    a = triangles[:, 0]
    b = triangles[:, 1]
    c = triangles[:, 2]
    ab = b - a
    ac = c - a
    ap = points - a

    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    d20 = np.einsum("ij,ij->i", ap, ab)
    d21 = np.einsum("ij,ij->i", ap, ac)
    denom = d00 * d11 - d01 * d01
    safe = np.abs(denom) > 1e-12

    v = np.zeros(points.shape[0], dtype=np.float32)
    w = np.zeros(points.shape[0], dtype=np.float32)
    v[safe] = (d11[safe] * d20[safe] - d01[safe] * d21[safe]) / denom[safe]
    w[safe] = (d00[safe] * d21[safe] - d01[safe] * d20[safe]) / denom[safe]
    u = 1.0 - v - w

    inside = (u >= 0.0) & (v >= 0.0) & (w >= 0.0) & safe
    bary = np.stack([u, v, w], axis=1)
    closest = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c

    outside = ~inside
    if outside.any():
        candidates = []
        candidate_bary = []
        for i0, i1 in ((0, 1), (1, 2), (2, 0)):
            p0 = triangles[outside, i0]
            p1 = triangles[outside, i1]
            edge = p1 - p0
            edge_len2 = np.einsum("ij,ij->i", edge, edge)
            t = np.zeros(edge_len2.shape[0], dtype=np.float32)
            edge_safe = edge_len2 > 1e-12
            t[edge_safe] = np.einsum("ij,ij->i", points[outside][edge_safe] - p0[edge_safe], edge[edge_safe]) / edge_len2[edge_safe]
            t = np.clip(t, 0.0, 1.0)
            q = p0 + t[:, None] * edge
            b_edge = np.zeros((t.shape[0], 3), dtype=np.float32)
            b_edge[:, i0] = 1.0 - t
            b_edge[:, i1] = t
            candidates.append(q)
            candidate_bary.append(b_edge)

        candidates = np.stack(candidates, axis=1)
        candidate_bary = np.stack(candidate_bary, axis=1)
        dist2 = np.sum((candidates - points[outside, None, :]) ** 2, axis=2)
        best = np.argmin(dist2, axis=1)
        rows = np.arange(best.shape[0])
        closest[outside] = candidates[rows, best]
        bary[outside] = candidate_bary[rows, best]

    distances = np.linalg.norm(points - closest, axis=1)
    return distances, bary


def identify_uv_seam_region(uv, faces, threshold=0.05, rings=2):
    """Detect abrupt UV-color jumps and expand them along mesh topology."""
    edges = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
        axis=0,
    )
    jumps = np.linalg.norm(uv[edges[:, 0]] - uv[edges[:, 1]], axis=1)
    seam_edges = edges[jumps >= threshold]
    seam_mask = np.zeros(len(uv), dtype=bool)
    if len(seam_edges):
        seam_mask[seam_edges.reshape(-1)] = True

    for _ in range(max(0, rings)):
        previous = seam_mask.copy()
        touches = previous[edges[:, 0]] | previous[edges[:, 1]]
        seam_mask[edges[touches].reshape(-1)] = True
        if np.array_equal(seam_mask, previous):
            break
    return seam_mask, len(seam_edges)


def restrict_seam_mask_to_torso(
    seam_mask,
    vertices,
    skin_weights,
    influence_threshold=0.5,
    min_height_fraction=0.30,
    max_height_fraction=0.82,
):
    """Keep seam vertices supported by torso joints and body-height bounds."""
    # pelvis/spine/neck/collars; intentionally excludes head and all limb joints.
    torso_joints = np.asarray([0, 3, 6, 9, 12, 13, 14], dtype=np.int64)
    torso_influence = skin_weights[:, torso_joints].sum(axis=1)

    height_axis = int(np.argmax(np.ptp(vertices, axis=0)))
    height_min = float(vertices[:, height_axis].min())
    height_extent = float(np.ptp(vertices[:, height_axis]))
    height_fraction = (
        vertices[:, height_axis] - height_min
    ) / max(height_extent, 1e-8)
    height_valid = (
        (height_fraction >= min_height_fraction)
        & (height_fraction <= max_height_fraction)
    )
    torso_valid = (torso_influence >= influence_threshold) & height_valid
    return seam_mask & torso_valid, height_axis, torso_influence, height_fraction


def bind_weights_by_uv(
    target_uv,
    target_vertices,
    target_faces,
    smplx_vt,
    smplx_ft,
    smplx_faces,
    smplx_weights,
    k_candidates=8,
    batch_size=65536,
    uv_match_threshold=None,
    uv_match_percentile=95.0,
    use_uv_inpaint=True,
    match_distance_mode="uv",
    smplx_observed_vertices=None,
    uv_seam_threshold=0.05,
    uv_seam_rings=2,
    uv_seam_region="torso",
    uv_seam_torso_influence=0.5,
    uv_seam_min_height=0.30,
    uv_seam_max_height=0.82,
):
    uv_triangles = smplx_vt[smplx_ft]
    uv_centroids = uv_triangles.mean(axis=1)
    tree = cKDTree(uv_centroids)

    weights = np.empty((target_uv.shape[0], smplx_weights.shape[1]), dtype=np.float32)
    smplx_vertex_indices = np.empty((target_uv.shape[0], 3), dtype=np.int64)
    barycentric = np.empty((target_uv.shape[0], 3), dtype=np.float32)
    uv_distances = np.empty(target_uv.shape[0], dtype=np.float32)

    for start in range(0, target_uv.shape[0], batch_size):
        end = min(start + batch_size, target_uv.shape[0])
        points = target_uv[start:end]
        _, candidate_faces = tree.query(points, k=k_candidates)
        if candidate_faces.ndim == 1:
            candidate_faces = candidate_faces[:, None]

        flat_points = np.repeat(points, candidate_faces.shape[1], axis=0)
        flat_faces = candidate_faces.reshape(-1)
        flat_triangles = uv_triangles[flat_faces]
        flat_distances, flat_bary = closest_points_on_uv_triangles(flat_points, flat_triangles)

        dist_matrix = flat_distances.reshape(points.shape[0], candidate_faces.shape[1])
        bary_matrix = flat_bary.reshape(points.shape[0], candidate_faces.shape[1], 3)
        best = np.argmin(dist_matrix, axis=1)
        rows = np.arange(points.shape[0])
        best_faces = candidate_faces[rows, best]
        best_bary = bary_matrix[rows, best]
        best_vertices = smplx_faces[best_faces]

        weights[start:end] = (
            smplx_weights[best_vertices[:, 0]] * best_bary[:, 0:1]
            + smplx_weights[best_vertices[:, 1]] * best_bary[:, 1:2]
            + smplx_weights[best_vertices[:, 2]] * best_bary[:, 2:3]
        )
        smplx_vertex_indices[start:end] = best_vertices
        barycentric[start:end] = best_bary
        uv_distances[start:end] = dist_matrix[rows, best]

    weights = weights / (weights.sum(axis=1, keepdims=True) + 1e-8)
    if smplx_observed_vertices is not None:
        corresponding_triangles = smplx_observed_vertices[smplx_vertex_indices]
        corresponding_points = np.sum(
            corresponding_triangles * barycentric[:, :, None], axis=1
        )
        spatial_distances = np.linalg.norm(
            target_vertices - corresponding_points, axis=1
        ).astype(np.float32)
    else:
        corresponding_points = None
        spatial_distances = None

    if match_distance_mode == "3d":
        if spatial_distances is None:
            raise ValueError(
                "match_distance_mode='3d' requires fitted SMPL-X vertices "
                "in the observed human-mesh coordinate system"
            )
        match_distances = spatial_distances
    elif match_distance_mode == "uv":
        match_distances = uv_distances
    else:
        raise ValueError(
            f"Unknown match_distance_mode={match_distance_mode!r}; use 'uv' or '3d'"
        )

    if uv_match_threshold is None:
        uv_match_threshold = float(
            np.percentile(match_distances, uv_match_percentile)
        )
    matched = match_distances <= uv_match_threshold
    seam_forced_unmatched = np.zeros(len(matched), dtype=bool)
    if uv_seam_threshold > 0:
        seam_mask, seam_edge_count = identify_uv_seam_region(
            target_uv,
            target_faces,
            threshold=uv_seam_threshold,
            rings=uv_seam_rings,
        )
        raw_seam_vertices = int(seam_mask.sum())
        if uv_seam_region == "torso":
            seam_mask, height_axis, _, _ = restrict_seam_mask_to_torso(
                seam_mask,
                target_vertices,
                weights,
                influence_threshold=uv_seam_torso_influence,
                min_height_fraction=uv_seam_min_height,
                max_height_fraction=uv_seam_max_height,
            )
            region_message = (
                f", raw_vertices={raw_seam_vertices}, region=torso, "
                f"height_axis={height_axis}, "
                f"height=[{uv_seam_min_height:.2f},{uv_seam_max_height:.2f}], "
                f"torso_influence>={uv_seam_torso_influence:.2f}"
            )
        elif uv_seam_region == "all":
            region_message = ", region=all"
        else:
            raise ValueError(
                f"Unknown uv_seam_region={uv_seam_region!r}; use 'torso' or 'all'"
            )
        seam_forced_unmatched = seam_mask.copy()
        matched_before_seam = int(matched.sum())
        matched[seam_mask] = False
        print(
            "-> forced UV seam region to unmatched: "
            f"edges={seam_edge_count}, vertices={int(seam_mask.sum())}, "
            f"removed_matches={matched_before_seam - int(matched.sum())}, "
            f"threshold={uv_seam_threshold:.4f}, rings={uv_seam_rings}"
            f"{region_message}"
        )

    print(
        "-> UV weight binding done: "
        f"mean_uv_dist={uv_distances.mean():.6f}, "
        f"max_uv_dist={uv_distances.max():.6f}"
    )
    if spatial_distances is not None:
        print(
            "-> UV-corresponding fitted SMPL-X 3D distance: "
            f"mean={spatial_distances.mean():.6f}, "
            f"median={np.median(spatial_distances):.6f}, "
            f"max={spatial_distances.max():.6f}"
        )
    print(
        f"-> matched vertices by {match_distance_mode} distance: "
        f"{matched.sum()} / {len(matched)} "
        f"(threshold={uv_match_threshold:.6f}, percentile={uv_match_percentile:.2f})"
    )

    if use_uv_inpaint:
        from src.utils import inpaint, smooth

        print("-> applying inpaint/smooth to unmatched UV-bound weights")
        inpainted, ok, solve = inpaint(target_vertices, target_faces, weights, matched, return_info=True)
        if not ok or not np.isfinite(inpainted).all():
            raise RuntimeError("Failed to compute finite skinning weights from UV anchors")
        print(f"-> UV weight solver: {solve['inpaint_method']}, isolated rows: {solve.get('isolated_rows', 0)}")
        smooth_distance = 0.05 * np.linalg.norm(target_vertices.max(axis=0) - target_vertices.min(axis=0))
        smoothed, _ = smooth(target_vertices, target_faces, inpainted, matched, smooth_distance)
        weights = smoothed / (smoothed.sum(axis=1, keepdims=True) + 1e-8)
    else:
        print("-> skipping UV inpaint/smooth; using raw UV-bound weights")

    return (
        weights.astype(np.float32),
        smplx_vertex_indices,
        barycentric,
        uv_distances,
        spatial_distances,
        corresponding_points,
        matched,
        seam_forced_unmatched,
        uv_match_threshold,
    )


def remove_distorted_faces(vertices, faces, vertex_colors=None, threshold=3.0):
    triangles = vertices[faces]
    edge_lengths = np.stack(
        [
            np.linalg.norm(triangles[:, 0] - triangles[:, 1], axis=1),
            np.linalg.norm(triangles[:, 1] - triangles[:, 2], axis=1),
            np.linalg.norm(triangles[:, 2] - triangles[:, 0], axis=1),
        ],
        axis=1,
    )
    avg_edge = edge_lengths.mean()
    face_mask = ~(edge_lengths > avg_edge * threshold).any(axis=1)
    kept_faces = faces[face_mask]
    kept_vids, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
    kept_colors = vertex_colors[kept_vids] if vertex_colors is not None else None
    return trimesh.Trimesh(
        vertices=vertices[kept_vids],
        faces=inverse.reshape((-1, 3)),
        vertex_colors=kept_colors,
        process=False,
    )


def remove_small_connected_components(mesh, min_faces=100, keep_largest=True):
    if min_faces <= 0 or len(mesh.faces) == 0:
        return mesh

    components = trimesh.graph.connected_components(
        mesh.face_adjacency,
        nodes=np.arange(len(mesh.faces)),
        min_len=1,
    )
    if len(components) <= 1:
        return mesh

    face_counts = np.asarray([len(comp) for comp in components], dtype=np.int64)
    largest_idx = int(np.argmax(face_counts))

    keep_face_mask = np.zeros(len(mesh.faces), dtype=bool)
    for idx, comp in enumerate(components):
        if len(comp) >= min_faces or (keep_largest and idx == largest_idx):
            keep_face_mask[np.asarray(comp, dtype=np.int64)] = True

    kept_faces = np.asarray(mesh.faces)[keep_face_mask]
    if len(kept_faces) == 0:
        return mesh

    kept_vids, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
    colors = np.asarray(mesh.visual.vertex_colors)
    kept_colors = colors[kept_vids] if colors.shape[0] == len(mesh.vertices) else None

    cleaned = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices)[kept_vids],
        faces=inverse.reshape((-1, 3)),
        vertex_colors=kept_colors,
        process=False,
    )
    removed = len(mesh.faces) - len(cleaned.faces)
    print(
        "-> removed small connected components: "
        f"components={len(components)}, min_faces={min_faces}, removed_faces={removed}"
    )
    return cleaned


def clean_deformed_mesh(vertices, faces, vertex_colors=None, long_edge_threshold=3.0, min_component_faces=100):
    mesh = remove_distorted_faces(
        vertices,
        faces,
        vertex_colors=vertex_colors,
        threshold=long_edge_threshold,
    )
    mesh = remove_small_connected_components(
        mesh,
        min_faces=min_component_faces,
        keep_largest=True,
    )
    return mesh


def smooth_skin_weights(weights, faces, num_iters=5, alpha=0.5):
    if num_iters <= 0:
        return weights

    num_vertices = weights.shape[0]
    neighbors = [set() for _ in range(num_vertices)]
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))

    smoothed = weights.astype(np.float32, copy=True)
    for _ in range(num_iters):
        next_weights = smoothed.copy()
        for vid, neigh in enumerate(neighbors):
            if not neigh:
                continue
            neigh_ids = np.fromiter(neigh, dtype=np.int64)
            neigh_mean = smoothed[neigh_ids].mean(axis=0)
            next_weights[vid] = (1.0 - alpha) * smoothed[vid] + alpha * neigh_mean
        smoothed = next_weights

    smoothed = np.clip(smoothed, 0.0, None)
    return smoothed / (smoothed.sum(axis=1, keepdims=True) + 1e-8)


def normalize_skin_weights(weights):
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.maximum(weights, 0.0)
    sums = weights.sum(axis=1, keepdims=True)
    invalid = sums[:, 0] < 1e-12
    if np.any(invalid):
        weights[invalid, 0] = 1.0
        sums = weights.sum(axis=1, keepdims=True)
    return weights / sums


def unique_undirected_edges(faces):
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
    ).astype(np.int64, copy=False)
    edges.sort(axis=1)
    return np.unique(edges, axis=0)


def topology_inpaint_skin_weights(
    vertices,
    faces,
    initial_weights,
    anchors,
    iterations=30,
    alpha=1.0,
):
    """Inpaint non-anchor weights along reconstructed mesh topology.

    A multi-source BFS first copies the closest *topological* anchor instead of
    the closest Euclidean point, which prevents nearby arm/torso sheets from
    exchanging weights. Jacobi diffusion then produces a smooth harmonic-like
    transition while keeping every reliable anchor fixed.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order

    vertex_count = len(vertices)
    anchors = np.asarray(anchors, dtype=bool)
    if anchors.shape != (vertex_count,):
        raise ValueError("Weight-anchor mask has an invalid shape")
    if not np.any(anchors):
        raise RuntimeError("No reliable anchors are available for weight inpainting")

    edges = unique_undirected_edges(np.asarray(faces, dtype=np.int64))
    row = np.concatenate((edges[:, 0], edges[:, 1]))
    col = np.concatenate((edges[:, 1], edges[:, 0]))
    adjacency = sp.csr_matrix(
        (np.ones(len(row), dtype=np.float32), (row, col)),
        shape=(vertex_count, vertex_count),
    )
    adjacency.sum_duplicates()

    # Connect a virtual super-node to all anchors and perform one multi-source
    # BFS. The inherited owner gives every unknown vertex a topology-respecting
    # initial weight, including vertices deep inside a Poisson-completed hole.
    anchor_ids = np.flatnonzero(anchors)
    graph_row = np.concatenate(
        (row, anchor_ids, np.full(len(anchor_ids), vertex_count, dtype=np.int64))
    )
    graph_col = np.concatenate(
        (col, np.full(len(anchor_ids), vertex_count, dtype=np.int64), anchor_ids)
    )
    graph = sp.csr_matrix(
        (np.ones(len(graph_row), dtype=np.uint8), (graph_row, graph_col)),
        shape=(vertex_count + 1, vertex_count + 1),
    )
    order, predecessors = breadth_first_order(
        graph, i_start=vertex_count, directed=False, return_predecessors=True
    )
    owner = np.full(vertex_count, -1, dtype=np.int64)
    for vertex in order[1:]:
        if vertex >= vertex_count:
            continue
        owner[vertex] = vertex if anchors[vertex] else owner[predecessors[vertex]]

    weights = normalize_skin_weights(
        np.asarray(initial_weights, dtype=np.float32).copy()
    )
    unknown = ~anchors
    reachable = unknown & (owner >= 0)
    weights[reachable] = weights[owner[reachable]]
    unreachable_count = int(np.count_nonzero(unknown & (owner < 0)))
    if unreachable_count:
        print(
            f"[Warning] {unreachable_count} repaired vertices are in components "
            "without a weight anchor; retaining closest-surface initialization"
        )

    unknown_ids = np.flatnonzero(unknown)
    if len(unknown_ids) and int(iterations) > 0:
        unknown_adjacency = adjacency[unknown_ids]
        degree = np.asarray(unknown_adjacency.sum(axis=1)).reshape(-1, 1)
        valid = degree[:, 0] > 0
        anchor_values = weights[anchors].copy()
        for _ in range(int(iterations)):
            averages = unknown_adjacency.dot(weights)
            averages[valid] /= degree[valid]
            updated = weights[unknown_ids].copy()
            updated[valid] = (
                (1.0 - float(alpha)) * updated[valid]
                + float(alpha) * averages[valid]
            )
            weights[unknown_ids] = normalize_skin_weights(updated)
            # Make the fixed-boundary condition explicit even though unknown
            # rows are the only rows updated above.
            weights[anchors] = anchor_values

    print(
        "-> topology weight inpainting: "
        f"anchors={int(anchors.sum())}/{vertex_count}, "
        f"unknown={int(unknown.sum())}, iterations={int(iterations)}, "
        f"alpha={float(alpha):g}"
    )
    return normalize_skin_weights(weights)


def transfer_repaired_attributes_with_inpainting(
    source_vertices,
    source_faces,
    source_weights,
    source_colors,
    source_uv,
    repaired_vertices,
    repaired_faces,
    anchor_edge_factor=2.0,
    anchor_normal_angle=60.0,
    inpaint_iterations=30,
    inpaint_alpha=1.0,
):
    """Transfer attributes and inpaint uncertain Poisson skin weights."""
    import igl
    from src.utils import (
        find_closest_point_on_surface,
        interpolate_attribute_from_bary,
    )

    source_vertices = np.asarray(source_vertices, dtype=np.float64)
    source_faces = np.asarray(source_faces, dtype=np.int64)
    repaired_vertices = np.asarray(repaired_vertices, dtype=np.float64)
    repaired_faces = np.asarray(repaired_faces, dtype=np.int64)
    squared_distance, face_ids, _, barycentric = find_closest_point_on_surface(
        repaired_vertices, source_vertices, source_faces
    )
    initial_weights = interpolate_attribute_from_bary(
        np.asarray(source_weights), barycentric, face_ids, source_faces
    )

    source_normals = np.asarray(
        igl.per_vertex_normals(source_vertices, source_faces), dtype=np.float64
    )
    repaired_normals = np.asarray(
        igl.per_vertex_normals(repaired_vertices, repaired_faces), dtype=np.float64
    )
    projected_normals = interpolate_attribute_from_bary(
        source_normals, barycentric, face_ids, source_faces
    )
    projected_length = np.linalg.norm(projected_normals, axis=1)
    repaired_length = np.linalg.norm(repaired_normals, axis=1)
    valid_normals = (projected_length > 1e-12) & (repaired_length > 1e-12)
    projected_normals[valid_normals] /= projected_length[valid_normals, None]
    repaired_normals[valid_normals] /= repaired_length[valid_normals, None]
    normal_cosine = np.einsum("ij,ij->i", projected_normals, repaired_normals)

    triangles = source_vertices[source_faces]
    source_edge_lengths = np.linalg.norm(
        np.concatenate(
            (
                triangles[:, 1] - triangles[:, 0],
                triangles[:, 2] - triangles[:, 1],
                triangles[:, 0] - triangles[:, 2],
            ),
            axis=0,
        ),
        axis=1,
    )
    source_edge_lengths = source_edge_lengths[
        np.isfinite(source_edge_lengths) & (source_edge_lengths > 1e-12)
    ]
    if len(source_edge_lengths) == 0:
        raise RuntimeError("Cannot estimate source edge length for weight anchors")
    typical_edge = float(np.median(source_edge_lengths))
    anchor_distance = typical_edge * float(anchor_edge_factor)
    anchors = (
        np.isfinite(squared_distance)
        & (squared_distance <= anchor_distance ** 2)
        & valid_normals
        & (
            normal_cosine
            >= np.cos(np.radians(float(anchor_normal_angle)))
        )
    )
    if not np.any(anchors):
        raise RuntimeError(
            "Poisson repair produced no reliable weight anchors; increase "
            "--repair-weight-anchor-edge-factor or normal angle"
        )
    weights = topology_inpaint_skin_weights(
        repaired_vertices,
        repaired_faces,
        initial_weights,
        anchors,
        iterations=inpaint_iterations,
        alpha=inpaint_alpha,
    ).astype(np.float32)

    colors = None
    if source_colors is not None:
        colors = interpolate_attribute_from_bary(
            np.asarray(source_colors, dtype=np.float64),
            barycentric,
            face_ids,
            source_faces,
        )
        colors = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    repaired_uv = interpolate_attribute_from_bary(
        np.asarray(source_uv, dtype=np.float64),
        barycentric,
        face_ids,
        source_faces,
    ).astype(np.float32)
    repaired_uv = np.clip(repaired_uv, 0.0, 1.0)
    print(
        "-> repaired attribute transfer: "
        f"typical source edge={typical_edge:.8f}, "
        f"anchor distance={anchor_distance:.8f}, "
        f"normal angle<={float(anchor_normal_angle):g} deg"
    )
    return weights, colors, repaired_uv, anchors, np.sqrt(squared_distance)


def preserve_original_hands_after_poisson(
    source_vertices,
    source_faces,
    source_weights,
    source_colors,
    source_uv,
    poisson_vertices,
    poisson_faces,
    poisson_weights,
    poisson_colors,
    poisson_uv,
    poisson_weight_anchors,
    poisson_source_distance,
    source_threshold=0.02,
    poisson_threshold=0.10,
):
    """Replace globally reconstructed hands with the untouched source hands.

    Screened Poisson operates on the complete surface, so protecting hand
    faces during the preceding stretched-face cleanup is not sufficient: the
    reconstruction can still smooth fingers together or close finger gaps.
    Hand and wrist skinning weights provide a stable semantic mask in T-pose.
    We remove the Poisson hand core and retain a slightly wider source hand
    patch, producing a short overlap band around each wrist instead of a
    visible open seam.
    """
    source_vertices = np.asarray(source_vertices, dtype=np.float64)
    source_faces = np.asarray(source_faces, dtype=np.int64)
    source_weights = np.asarray(source_weights, dtype=np.float32)
    source_uv = np.asarray(source_uv, dtype=np.float32)
    poisson_vertices = np.asarray(poisson_vertices, dtype=np.float64)
    poisson_faces = np.asarray(poisson_faces, dtype=np.int64)
    poisson_weights = np.asarray(poisson_weights, dtype=np.float32)
    poisson_uv = np.asarray(poisson_uv, dtype=np.float32)
    poisson_weight_anchors = np.asarray(poisson_weight_anchors, dtype=bool)
    poisson_source_distance = np.asarray(
        poisson_source_distance, dtype=np.float64
    )

    joint_count = min(source_weights.shape[1], poisson_weights.shape[1])
    if joint_count < 22:
        raise ValueError(
            "Hand preservation requires at least 22 SMPL-X joint weights"
        )
    left_hand_joints = [20]
    right_hand_joints = [21]
    if joint_count >= 55:
        left_hand_joints.extend(range(25, 40))
        right_hand_joints.extend(range(40, 55))

    def hand_score(weights):
        return np.maximum(
            weights[:, left_hand_joints].sum(axis=1),
            weights[:, right_hand_joints].sum(axis=1),
        )

    source_score = hand_score(source_weights)
    poisson_score = hand_score(poisson_weights)
    source_hand_faces = np.any(
        source_score[source_faces] >= float(source_threshold), axis=1
    )
    poisson_hand_faces = np.any(
        poisson_score[poisson_faces] >= float(poisson_threshold), axis=1
    )
    if not np.any(source_hand_faces):
        raise RuntimeError(
            "No source hand faces matched --hand-preserve-source-threshold"
        )
    if not np.any(poisson_hand_faces):
        raise RuntimeError(
            "No Poisson hand faces matched --hand-preserve-poisson-threshold"
        )

    kept_poisson_faces = poisson_faces[~poisson_hand_faces]
    source_patch_faces = source_faces[source_hand_faces]
    source_offset = len(poisson_vertices)
    combined_vertices = np.concatenate(
        (poisson_vertices, source_vertices), axis=0
    )
    combined_faces = np.concatenate(
        (kept_poisson_faces, source_patch_faces + source_offset), axis=0
    )
    combined_weights = np.concatenate(
        (poisson_weights, source_weights), axis=0
    )
    combined_uv = np.concatenate((poisson_uv, source_uv), axis=0)
    combined_anchors = np.concatenate(
        (poisson_weight_anchors, np.ones(len(source_vertices), dtype=bool))
    )
    combined_distance = np.concatenate(
        (poisson_source_distance, np.zeros(len(source_vertices)))
    )
    combined_colors = None
    if poisson_colors is not None and source_colors is not None:
        combined_colors = np.concatenate(
            (np.asarray(poisson_colors), np.asarray(source_colors)), axis=0
        )

    # Drop all unreferenced Poisson-hand and non-hand source vertices while
    # preserving the exact positions/topology of every retained source face.
    used_vertices, remapped_faces = np.unique(
        combined_faces.reshape(-1), return_inverse=True
    )
    combined_vertices = combined_vertices[used_vertices]
    combined_faces = remapped_faces.reshape(-1, 3).astype(np.int64)
    combined_weights = combined_weights[used_vertices]
    combined_uv = combined_uv[used_vertices]
    combined_anchors = combined_anchors[used_vertices]
    combined_distance = combined_distance[used_vertices]
    if combined_colors is not None:
        combined_colors = combined_colors[used_vertices]

    print(
        "-> preserved original hands after Poisson: "
        f"removed_poisson_faces={int(poisson_hand_faces.sum())}, "
        f"added_source_faces={int(source_hand_faces.sum())}, "
        f"source_threshold={float(source_threshold):g}, "
        f"poisson_threshold={float(poisson_threshold):g}"
    )
    return (
        combined_vertices,
        combined_faces,
        combined_weights,
        combined_colors,
        combined_uv,
        combined_anchors,
        combined_distance,
    )


def export_mesh(path, vertices, faces, vertex_colors=None):
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=vertex_colors,
        process=False,
    )
    mesh.export(path)
    print(f"-> saved {path}")


def export_unmatched_diagnostic(path, vertices, faces, matched):
    """Export a diagnostic mesh with unmatched vertices colored red."""
    colors = np.full((len(vertices), 4), [160, 160, 160, 255], dtype=np.uint8)
    colors[~matched] = [255, 0, 0, 255]
    export_mesh(path, vertices, faces, vertex_colors=colors)
    print(
        "-> UV correspondence diagnostic: "
        f"matched(gray)={matched.sum()}, unmatched(red)={(~matched).sum()}"
    )


def load_amass_motion(path, device, start_frame=0, end_frame=None, stride=1):
    """Load an AMASS archive and convert its pose layout to SMPL-X's 55 joints."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"AMASS motion does not exist: {path}")
    if stride < 1:
        raise ValueError("AMASS frame stride must be at least 1")

    with np.load(path, allow_pickle=True) as motion:
        if "poses" not in motion:
            raise KeyError(f"{path} has no 'poses' array")
        poses = np.asarray(motion["poses"], dtype=np.float32)
        trans = np.asarray(
            motion["trans"] if "trans" in motion else np.zeros((len(poses), 3)),
            dtype=np.float32,
        )
        fps = 30.0
        for key in ("mocap_framerate", "mocap_frame_rate"):
            if key in motion:
                fps = float(np.asarray(motion[key]).reshape(-1)[0])
                break

    if poses.ndim != 2 or poses.shape[1] < 66:
        raise ValueError(
            f"Expected AMASS poses shaped [frames, >=66], got {poses.shape}"
        )
    if len(trans) != len(poses):
        raise ValueError("AMASS 'poses' and 'trans' have different frame counts")

    frame_slice = slice(start_frame, end_frame, stride)
    poses = poses[frame_slice]
    trans = trans[frame_slice]
    if len(poses) == 0:
        raise ValueError("The selected AMASS frame range is empty")

    # AMASS SMPL-H: root + 21 body joints + 30 hand joints (156 values).
    # SMPL-X inserts jaw and two eyes between body and hands. Some archives
    # already contain the complete 55-joint/165-value SMPL-X layout.
    smplx_pose = np.zeros((len(poses), 55, 3), dtype=np.float32)
    if poses.shape[1] >= 165:
        smplx_pose[:] = poses[:, :165].reshape(-1, 55, 3)
        layout = "SMPL-X"
    else:
        smplx_pose[:, :22] = poses[:, :66].reshape(-1, 22, 3)
        if poses.shape[1] >= 156:
            smplx_pose[:, 25:55] = poses[:, 66:156].reshape(-1, 30, 3)
            layout = "SMPL-H (body + hands)"
        else:
            layout = "body-only"

    print(
        f"-> loaded AMASS: {path}, layout={layout}, frames={len(poses)}, "
        f"source_fps={fps:g}, stride={stride}"
    )
    return (
        torch.from_numpy(smplx_pose).to(device=device),
        torch.from_numpy(trans).to(device=device),
        fps / stride,
    )


def load_lhm_smplx_motion(
    smplx_params_dir,
    device,
    fps,
    start_frame=0,
    end_frame=None,
    stride=1,
):
    """Load the per-frame SMPL-X JSON files produced by LHM Video2Motion."""
    smplx_params_dir = Path(smplx_params_dir)
    json_paths = sorted(smplx_params_dir.glob("*.json"))
    if not json_paths:
        raise FileNotFoundError(
            f"No LHM SMPL-X JSON files found in: {smplx_params_dir}"
        )
    if stride < 1:
        raise ValueError("Motion frame stride must be at least 1")

    poses = np.zeros((len(json_paths), 55, 3), dtype=np.float32)
    translations = np.zeros((len(json_paths), 3), dtype=np.float32)
    for frame_index, json_path in enumerate(json_paths):
        with open(json_path, "r") as file:
            params = json.load(file)

        required = ("root_pose", "body_pose", "jaw_pose", "lhand_pose", "rhand_pose")
        missing = [key for key in required if key not in params]
        if missing:
            raise KeyError(
                f"{json_path} is missing LHM SMPL-X fields: {', '.join(missing)}"
            )
        poses[frame_index, 0] = np.asarray(params["root_pose"], dtype=np.float32).reshape(3)
        poses[frame_index, 1:22] = np.asarray(
            params["body_pose"], dtype=np.float32
        ).reshape(21, 3)
        poses[frame_index, 22] = np.asarray(params["jaw_pose"], dtype=np.float32).reshape(3)
        poses[frame_index, 23] = np.asarray(
            params.get("leye_pose", [0.0, 0.0, 0.0]), dtype=np.float32
        ).reshape(3)
        poses[frame_index, 24] = np.asarray(
            params.get("reye_pose", [0.0, 0.0, 0.0]), dtype=np.float32
        ).reshape(3)
        poses[frame_index, 25:40] = np.asarray(
            params["lhand_pose"], dtype=np.float32
        ).reshape(15, 3)
        poses[frame_index, 40:55] = np.asarray(
            params["rhand_pose"], dtype=np.float32
        ).reshape(15, 3)
        translations[frame_index] = np.asarray(
            params.get("trans", [0.0, 0.0, 0.0]), dtype=np.float32
        ).reshape(3)

    frame_slice = slice(start_frame, end_frame, stride)
    poses = poses[frame_slice]
    translations = translations[frame_slice]
    if len(poses) == 0:
        raise ValueError("The selected video-motion frame range is empty")
    print(
        f"-> loaded LHM video motion: {smplx_params_dir}, frames={len(poses)}, "
        f"source_fps={fps:g}, stride={stride}"
    )
    return (
        torch.from_numpy(poses).to(device=device),
        torch.from_numpy(translations).to(device=device),
        float(fps) / stride,
    )


def fit_motion_video_with_lhm(
    motion_video,
    output_root,
    device,
    lhm_root=None,
    lhm_model_path=None,
    fitting_steps=(30, 50),
    kp_mode="vitpose",
    visualize_fit=False,
):
    """Run LHM's Video2Motion pipeline and return its SMPL-X JSON directory."""
    motion_video = Path(motion_video).resolve()
    if lhm_root is None:
        raise ValueError("lhm_root is required when driving from a motion video")
    lhm_root = Path(lhm_root).resolve()
    if not motion_video.is_file():
        raise FileNotFoundError(f"Motion video does not exist: {motion_video}")
    if not lhm_root.is_dir():
        raise FileNotFoundError(f"LHM project does not exist: {lhm_root}")
    if lhm_model_path is None:
        lhm_model_path = lhm_root / "pretrained_models" / "human_model_files"
    lhm_model_path = Path(lhm_model_path).resolve()
    if not lhm_model_path.exists():
        raise FileNotFoundError(f"LHM human model files do not exist: {lhm_model_path}")

    def read_video_fps(path):
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS)) if capture.isOpened() else 0.0
        finally:
            capture.release()
        return fps if fps > 0 else 30.0

    # LHM's bundled examples already contain the fitted JSON sequence beside
    # the source video. Prefer it over importing/running the heavy fitting stack.
    adjacent_params = motion_video.parent / "smplx_params"
    if any(adjacent_params.glob("*.json")):
        print(f"-> using SMPL-X parameters beside motion video: {adjacent_params}")
        return adjacent_params, read_video_fps(motion_video)

    video_stat = motion_video.stat()
    cache_key = hashlib.sha1(
        (
            f"{motion_video}:{video_stat.st_size}:{video_stat.st_mtime_ns}:"
            f"{tuple(fitting_steps)}:{kp_mode}"
        ).encode()
    ).hexdigest()[:10]
    fit_root = Path(output_root) / "motion_fits" / f"{motion_video.stem}_{cache_key}"
    cached_params = fit_root / "smplx_params"
    metadata_path = fit_root / "motion_metadata.json"
    if any(cached_params.glob("*.json")):
        print(f"-> reusing cached LHM video fit: {cached_params}")
        cached_fps = 30.0
        if metadata_path.is_file():
            with open(metadata_path, "r") as file:
                cached_fps = float(json.load(file).get("fps", cached_fps))
        return cached_params, cached_fps

    # LHM uses project-root imports such as `engine.*`; add it lazily so the
    # AMASS path remains independent of the LHM installation.
    lhm_root_string = str(lhm_root)
    if lhm_root_string not in sys.path:
        sys.path.insert(0, lhm_root_string)
    try:
        from engine.pose_estimation.video2motion import Video2MotionPipeline
    except Exception as error:
        raise RuntimeError(
            "Could not import LHM Video2MotionPipeline. For a new video, run "
            "in an environment containing LHM's dependencies (the LHM setup "
            "requires mmcv==1.3.9), or place pre-fitted JSON files in a "
            "'smplx_params' directory beside the video."
        ) from error

    fit_root.mkdir(parents=True, exist_ok=True)
    print(f"-> fitting motion video with LHM: {motion_video}")
    pipeline = Video2MotionPipeline(
        model_path=str(lhm_model_path),
        fitting_steps=list(fitting_steps),
        device=str(device),
        kp_mode=kp_mode,
        visualize=visualize_fit,
    )
    smplx_params_dir = pipeline(
        str(motion_video), str(fit_root), is_file_only=True
    )
    fitted_fps = float(pipeline.fps)
    with open(metadata_path, "w") as file:
        json.dump(
            {"fps": fitted_fps, "motion_video": str(motion_video)},
            file,
            indent=2,
        )
    return Path(smplx_params_dir), fitted_fps


def load_motion_source(
    device,
    output_root,
    amass_path=None,
    motion_video=None,
    start_frame=0,
    end_frame=None,
    frame_stride=1,
    lhm_root=None,
    lhm_model_path=None,
    lhm_fitting_steps=(30, 50),
    lhm_kp_mode="vitpose",
    visualize_motion_fit=False,
):
    """Return a common SMPL-X motion representation from AMASS or a video."""
    if bool(amass_path) == bool(motion_video):
        raise ValueError("Specify exactly one of --amass-path or --motion-video")
    if amass_path:
        return load_amass_motion(
            amass_path,
            device,
            start_frame=start_frame,
            end_frame=end_frame,
            stride=frame_stride,
        )

    smplx_params_dir, fitted_fps = fit_motion_video_with_lhm(
        motion_video=motion_video,
        output_root=output_root,
        device=device,
        lhm_root=lhm_root,
        lhm_model_path=lhm_model_path,
        fitting_steps=lhm_fitting_steps,
        kp_mode=lhm_kp_mode,
        visualize_fit=visualize_motion_fit,
    )
    return load_lhm_smplx_motion(
        smplx_params_dir,
        device,
        fps=fitted_fps,
        start_frame=start_frame,
        end_frame=end_frame,
        stride=frame_stride,
    )


def look_at(eye, target, up=np.array([0.0, 0.0, 1.0])):
    forward = eye - target
    forward /= max(np.linalg.norm(forward), 1e-8)
    right = np.cross(up, forward)
    if np.linalg.norm(right) < 1e-8:
        right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right /= max(np.linalg.norm(right), 1e-8)
    camera_up = np.cross(forward, right)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = right
    pose[:3, 1] = camera_up
    pose[:3, 2] = forward
    pose[:3, 3] = eye
    return pose


def vertex_colors_srgb_to_linear(vertex_colors):
    """Convert uint8/float sRGB vertex colors for pyrender's linear PBR shader."""
    if vertex_colors is None:
        return None
    colors = np.asarray(vertex_colors)
    if colors.ndim != 2 or colors.shape[1] < 3:
        return colors

    rgba = colors.astype(np.float32, copy=True)
    input_is_uint8 = np.issubdtype(colors.dtype, np.integer) or rgba.max(initial=0.0) > 1.0
    if input_is_uint8:
        rgba /= 255.0
    # Pyrender's mesh fragment shader encodes its final RGB with pow(1/2.2),
    # so this exact inverse preserves the OBJ values after rasterization.
    rgba[:, :3] = np.power(np.clip(rgba[:, :3], 0.0, 1.0), 2.2)
    # Trimesh handles uint8 vertex colors consistently across versions.
    return np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)


def animate_and_render(
    engine,
    v_tpose,
    weights,
    faces,
    vertex_colors,
    betas,
    output_root,
    video_path,
    amass_path=None,
    motion_video=None,
    start_frame=0,
    end_frame=None,
    frame_stride=1,
    output_fps=None,
    width=800,
    height=800,
    camera_distance=3.5,
    camera_zoom=1.0,
    lhm_root=None,
    lhm_model_path=None,
    lhm_fitting_steps=(30, 50),
    lhm_kp_mode="vitpose",
    visualize_motion_fit=False,
    motion_data=None,
    driven_mesh_dir=None,
    driven_mesh_interval=20,
    amass_camera_mode="fixed-x",
):
    """Drive a clothed T-pose mesh with AMASS or video-fitted SMPL-X motion."""
    # Import render dependencies only for the animation stage, so weight/T-pose
    # processing remains usable in environments without an OpenGL renderer.
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import cv2
    import pyrender

    if motion_data is None:
        motion_data = load_motion_source(
            device=engine.device,
            output_root=output_root,
            amass_path=amass_path,
            motion_video=motion_video,
            start_frame=start_frame,
            end_frame=end_frame,
            frame_stride=frame_stride,
            lhm_root=lhm_root,
            lhm_model_path=lhm_model_path,
            lhm_fitting_steps=lhm_fitting_steps,
            lhm_kp_mode=lhm_kp_mode,
            visualize_motion_fit=visualize_motion_fit,
        )
    poses, translations, source_fps = motion_data
    fps = float(output_fps) if output_fps is not None else source_fps
    if fps <= 0:
        raise ValueError("Output FPS must be positive")
    if driven_mesh_interval < 1:
        raise ValueError("Driven mesh interval must be at least 1")
    if camera_zoom <= 0:
        raise ValueError("Camera zoom must be positive")
    valid_camera_modes = {"fixed-x", "first-frame-front", "follow-root"}
    if amass_camera_mode not in valid_camera_modes:
        raise ValueError(
            f"Unknown AMASS camera mode {amass_camera_mode!r}; expected one of "
            f"{sorted(valid_camera_modes)}"
        )

    amass_front_direction = None
    amass_camera_up = None
    if not motion_video and amass_camera_mode == "first-frame-front":
        first_root_rotation = batch_rodrigues(
            poses[0, 0].reshape(1, 3)
        )[0].detach().cpu().numpy()
        amass_front_direction = first_root_rotation @ np.array(
            [0.0, 0.0, 1.0]
        )
        amass_camera_up = first_root_rotation @ np.array([0.0, 1.0, 0.0])
        amass_front_direction /= max(
            np.linalg.norm(amass_front_direction), 1e-8
        )
        amass_camera_up /= max(np.linalg.norm(amass_camera_up), 1e-8)
        print(
            "-> AMASS camera aligned to the actor's first-frame front: "
            f"direction={np.round(amass_front_direction, 4).tolist()}"
        )

    if driven_mesh_dir is not None:
        driven_mesh_dir = Path(driven_mesh_dir)
        driven_mesh_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"-> saving driven meshes every {driven_mesh_interval} frames "
            f"to {driven_mesh_dir}"
        )

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer: {video_path}")

    # Pyrender applies a final gamma curve to PBR output. The source OBJ vertex
    # colors are sRGB, so feed their linear equivalents to recover the original
    # colors after that curve. Pure ambient illumination avoids pose-dependent
    # brightness and hue changes from surface normals.
    scene = pyrender.Scene(
        bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[1.0, 1.0, 1.0]
    )
    camera_node = scene.add(pyrender.PerspectiveCamera(yfov=np.pi / 3.0))
    light_node = scene.add(
        pyrender.DirectionalLight(color=np.ones(3), intensity=0.0)
    )
    renderer = pyrender.OffscreenRenderer(width, height)
    skeleton_vertices = engine.shaped_smplx_vertices(betas)
    joints = vertices2joints(engine.model.J_regressor, skeleton_vertices)
    colors = vertex_colors_srgb_to_linear(vertex_colors)

    print(
        f"-> rendering {len(poses)} frames to {video_path} at {fps:g} FPS, "
        f"camera zoom {camera_zoom:g}x"
    )
    try:
        with torch.no_grad():
            for frame_index in range(len(poses)):
                rot_mats = batch_rodrigues(poses[frame_index].reshape(-1, 3)).view(
                    1, 55, 3, 3
                )
                _, transforms = batch_rigid_transform(
                    rot_mats, joints, engine.model.parents
                )
                posed = engine.apply_lbs(v_tpose, weights, transforms)
                final_vertices = (
                    posed + translations[frame_index].view(1, 3)
                ).detach().cpu().numpy()

                frame_mesh = trimesh.Trimesh(
                    vertices=final_vertices,
                    faces=faces,
                    vertex_colors=colors,
                    process=False,
                )
                if (
                    driven_mesh_dir is not None
                    and frame_index % driven_mesh_interval == 0
                ):
                    mesh_path = driven_mesh_dir / f"frame_{frame_index:06d}.obj"
                    trimesh.Trimesh(
                        vertices=final_vertices,
                        faces=faces,
                        vertex_colors=vertex_colors,
                        process=False,
                    ).export(mesh_path)
                mesh_node = scene.add(pyrender.Mesh.from_trimesh(frame_mesh, smooth=False))
                center = final_vertices.mean(axis=0)
                extent = np.linalg.norm(np.ptp(final_vertices, axis=0))
                # Zoom the nominal camera distance, but retain the automatic
                # safeguard for wide poses so hands and feet are not cropped.
                view_distance = max(camera_distance / camera_zoom, extent * 0.9)
                if motion_video:
                    # LHM/video SMPL-X is Y-up and faces along the Z axis.
                    # Its front faces +Z, so place the camera on -Z. LHM's
                    # image-space vertical is opposite to this renderer's +Y,
                    # therefore use -Y as camera-up to keep the person upright.
                    eye = center + np.array(
                        [0.0, extent * 0.08, -view_distance]
                    )
                    camera_pose = look_at(
                        eye,
                        center,
                        up=np.array([0.0, -1.0, 0.0]),
                    )
                else:
                    if amass_camera_mode == "fixed-x":
                        # Legacy AMASS rendering convention.
                        camera_direction = np.array([1.0, 0.0, 0.0])
                        camera_up = np.array([0.0, 0.0, 1.0])
                    elif amass_camera_mode == "follow-root":
                        root_rotation = rot_mats[0, 0].detach().cpu().numpy()
                        camera_direction = root_rotation @ np.array(
                            [0.0, 0.0, 1.0]
                        )
                        camera_up = root_rotation @ np.array([0.0, 1.0, 0.0])
                    else:
                        camera_direction = amass_front_direction
                        camera_up = amass_camera_up

                    camera_direction = camera_direction / max(
                        np.linalg.norm(camera_direction), 1e-8
                    )
                    camera_up = camera_up / max(
                        np.linalg.norm(camera_up), 1e-8
                    )
                    eye = (
                        center
                        + camera_direction * view_distance
                        + camera_up * extent * 0.12
                    )
                    camera_pose = look_at(eye, center, up=camera_up)
                scene.set_pose(camera_node, camera_pose)
                scene.set_pose(light_node, camera_pose)
                color, _ = renderer.render(scene)
                writer.write(cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
                scene.remove_node(mesh_node)
                if frame_index % 20 == 0 or frame_index + 1 == len(poses):
                    print(f"-> render progress: {frame_index + 1}/{len(poses)}")
    finally:
        writer.release()
        renderer.delete()
    print(f"-> saved animation video: {video_path}")
    if driven_mesh_dir is not None:
        print(f"-> saved driven mesh sequence: {driven_mesh_dir}")


def _valid_weights(vertices, weights):
    """Fill missing skin weights from the closest valid source before inversion."""
    weights = np.asarray(weights).copy()
    totals = weights.sum(axis=1)
    missing = ~np.isfinite(weights).all(axis=1) | (totals < 1e-5)
    if missing.all():
        raise ValueError("No valid skin weights to invert")
    if missing.any():
        valid = np.flatnonzero(~missing)
        _, nearest = cKDTree(vertices[valid]).query(vertices[missing])
        weights[missing] = weights[valid[nearest]]
    return weights / weights.sum(axis=1, keepdims=True), int(missing.sum())


def _inverse_lbs(vertices, weights, transforms):
    """Solve the blended affine transforms in float64 in bounded CPU batches."""
    matrices = transforms.detach().cpu().numpy().reshape(55, 16).astype(np.float64)
    result = np.empty_like(vertices, dtype=np.float32)
    for start in range(0, len(vertices), 32768):
        block = slice(start, start + 32768)
        affine = (weights[block].astype(np.float64) @ matrices).reshape(-1, 4, 4)
        linear = affine[:, :3, :3]
        rhs = (vertices[block] - affine[:, :3, 3])[:, :, None]
        rest = np.linalg.solve(linear, rhs)
        if not np.isfinite(rest).all() or np.abs(linear @ rest - rhs).max() > 1e-6:
            raise ValueError("Unstable inverse skinning at block %d" % start)
        result[block] = rest[:, :, 0]
    return result


@torch.no_grad()
def _leg_repair_pose(engine, rest, weights, full_pose, betas):
    """Use fitted leg rotations only during cleanup and surface reconstruction."""
    leg_pose = torch.zeros_like(full_pose)
    joints = [1, 2, 4, 5, 7, 8, 10, 11]
    leg_pose[:, joints] = full_pose[:, joints]
    transforms, _ = engine.compute_lbs_matrices(leg_pose, betas)
    mesh = engine.apply_lbs(engine.to_tensor(rest), engine.to_tensor(weights), transforms)
    body = engine.posed_smplx_vertices(leg_pose, betas)
    return mesh.cpu().numpy(), body.cpu().numpy(), transforms


def _lower_cross_faces(vertices, faces, weights):
    below = vertices[:, 1] < -0.70
    region = faces[below[faces].all(axis=1)]
    side = weights[:, [1, 4, 7, 10]].sum(1) - weights[:, [2, 5, 8, 11]].sum(1)
    values = side[region]
    return int(((values.min(1) < 0) & (values.max(1) >= 0)).sum())


@torch.no_grad()
def _correct_hand_rest_pose(engine, vertices, weights, params, old_transforms, betas):
    """Undo the fitted finger rotations once, keeping the lower garment fixed."""
    if any(params.get(k) is None for k in ("left_hand_pose", "right_hand_pose")):
        print("[Warning] Missing fitted hand poses. Keeping original hands.")
        return vertices, {"applied": False, "reason": "missing fitted hand parameters"}
    lower = vertices[:, 1] < -0.70
    mask = (weights[:, 25:] != 0).any(axis=1)
    indices = np.flatnonzero(mask & ~lower)
    if not len(indices):
        print("[Warning] No finger-weighted vertices. Keeping original hands.")
        return vertices, {"applied": False, "reason": "no finger weights"}
    fitted = engine.get_full_pose(params, use_hands=True)[0].clone()
    fitted[:, 25:] += engine.model.pose_mean.view(1, 55, 3)[:, 25:]
    hand_transforms, _ = engine.compute_lbs_matrices(fitted, betas)
    hand_weights = engine.to_tensor(weights[indices])
    observed = engine.apply_lbs(engine.to_tensor(vertices[indices]), hand_weights, old_transforms)
    fixed = _inverse_lbs(observed.cpu().numpy(), weights[indices], hand_transforms)
    projected = engine.apply_lbs(engine.to_tensor(fixed), hand_weights, hand_transforms)
    error = float(torch.linalg.vector_norm(projected - observed, dim=1).max())
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError(f"Hand reprojection failed: {error}")
    corrected = vertices.copy()
    corrected[indices] = fixed
    return corrected, {
        "applied": True,
        "affected": int(len(indices)),
        "skirt_locked": int((mask & lower).sum()),
        "leg_unchanged": bool(np.array_equal(vertices[lower], corrected[lower])),
        "roundtrip": error,
    }


def run_animation_pipeline(
    input_id,
    mesh_directory=None,
    uv_mesh_path=None,
    color_mesh_path=None,
    params_path=None,
    amass_path=None,
    motion_video=None,
    input_folder=".",
    output_folder=None,
    model_path=DEFAULT_SMPLX_MODELS,
    device="cuda",
    smooth_iters=0,
    smooth_alpha=0.5,
    uv_match_threshold=None,
    uv_match_percentile=95.0,
    use_uv_inpaint=True,
    match_distance_mode="uv",
    video_path=None,
    start_frame=0,
    end_frame=None,
    frame_stride=1,
    output_fps=None,
    render_width=800,
    render_height=800,
    camera_distance=3.5,
    camera_zoom=1.7,
    amass_camera_mode="first-frame-front",
    lhm_root=None,
    lhm_model_path=None,
    lhm_fitting_steps=(30, 50),
    lhm_kp_mode="vitpose",
    visualize_motion_fit=False,
    uv_seam_threshold=0.05,
    uv_seam_rings=2,
    uv_seam_region="torso",
    uv_seam_torso_influence=0.5,
    uv_seam_min_height=0.30,
    uv_seam_max_height=0.82,
    tpose_repair="none",
    repair_stretch_threshold=3.0,
    repair_long_edge_factor=8.0,
    repair_cleanup_rings=3,
    repair_contact_weight_threshold=0.15,
    repair_global_cleanup=False,
    poisson_depth=10,
    poisson_scale=1.1,
    poisson_max_points=300000,
    poisson_use_all_layers=False,
    poisson_outer_normal_threshold=-0.1,
    poisson_min_component_area_ratio=0.005,
    poisson_preserve_hands=True,
    hand_preserve_source_threshold=0.02,
    hand_preserve_poisson_threshold=0.10,
    repair_weight_anchor_edge_factor=2.0,
    repair_weight_normal_angle=60.0,
    repair_weight_inpaint_iterations=30,
    repair_weight_inpaint_alpha=1.0,
    repair_only=False,
    save_driven_meshes=False,
    render_frame_comparison=False,
    driven_mesh_interval=100,
    driven_mesh_output_dir=None,
    comparison_image_size=1600,
    comparison_tile_size=256,
    comparison_columns=8,
    comparison_sheet=False,
    legacy_tpose_repair=False,
):
    mesh_directory = (
        Path(mesh_directory).expanduser().resolve()
        if mesh_directory is not None else None
    )
    if amass_path and motion_video:
        raise ValueError("Choose a single motion source")
    motion = amass_path or motion_video
    if not motion and not repair_only:
        raise ValueError("Animation requires a motion source")
    motion_path = Path(motion).expanduser().resolve() if motion else None
    if mesh_directory is not None:
        if not mesh_directory.is_dir():
            raise FileNotFoundError(
                f"Mesh directory does not exist: {mesh_directory}"
            )
        input_id = input_id or mesh_directory.name
        method_root = mesh_directory.parent
        if output_folder:
            output_folder = Path(output_folder).expanduser()
        elif motion_path:
            output_folder = mesh_directory / "results" / motion_path.stem
        else:
            output_folder = mesh_directory / "rig"
        if uv_mesh_path is None:
            uv_candidates = (
                method_root / "obj" / input_id / f"{input_id}_uv.obj",
                mesh_directory / f"{input_id}_uv.glb",
                mesh_directory / f"{input_id}_uv.obj",
            )
            uv_mesh_path = next(
                (path for path in uv_candidates if path.is_file()), None
            )
            if uv_mesh_path is None:
                raise FileNotFoundError(
                    "Could not find a UV-coded mesh; tried:\n  "
                    + "\n  ".join(map(str, uv_candidates))
                )
        if color_mesh_path is None:
            color_candidates = (
                mesh_directory / f"{input_id}_sample.glb",
                mesh_directory / f"{input_id}_sample.obj",
                mesh_directory / f"{input_id}.glb",
                mesh_directory / f"{input_id}.obj",
            )
            color_mesh_path = next(
                (path for path in color_candidates if path.is_file()), None
            )
            if color_mesh_path is None:
                raise FileNotFoundError(
                    "Could not find a colored driven mesh; tried:\n  "
                    + "\n  ".join(map(str, color_candidates))
                )
        if params_path is None:
            params_path = (
                method_root / "smplx" / input_id / "optimized_params.pkl"
            )
        input_folder = str(method_root)

    cfg = ProjectConfig(
        input_id,
        input_folder=input_folder,
        output_folder=output_folder,
        model_path=model_path,
    )
    if mesh_directory is not None:
        # Match new_animate_double's compact results/<motion>/ layout.
        cfg.mesh_dir = cfg.output_root
        cfg.weights_dir = cfg.output_root
        cfg.mesh_dir.mkdir(parents=True, exist_ok=True)
    engine = SMPLXEngine(cfg, device=device)
    # Validate animation inputs before binding. A rest rig needs no target poses.
    if not repair_only:
        motion_data = load_motion_source(
            device=engine.device,
            output_root=cfg.output_root.parent,
            amass_path=amass_path,
            motion_video=motion_video,
            start_frame=start_frame,
            end_frame=end_frame,
            frame_stride=frame_stride,
            lhm_root=lhm_root,
            lhm_model_path=lhm_model_path,
            lhm_fitting_steps=lhm_fitting_steps,
            lhm_kp_mode=lhm_kp_mode,
            visualize_motion_fit=visualize_motion_fit,
        )
    uv_mesh_path = Path(uv_mesh_path) if uv_mesh_path else cfg.default_uv_mesh_path
    color_mesh_path = Path(color_mesh_path) if color_mesh_path else cfg.default_color_mesh_path

    params_path = Path(params_path) if params_path else cfg.params_path
    if not params_path.is_file():
        raise FileNotFoundError(f"SMPL-X fitted parameters do not exist: {params_path}")
    with open(params_path, "rb") as f:
        raw_params = pickle.load(f)

    print("-> resolved input/output paths:")
    if mesh_directory is not None:
        print(f"   mesh folder : {mesh_directory}")
        if not repair_only:
            print(f"   motion      : {motion_path}")
    print(f"   UV mesh     : {uv_mesh_path}")
    print(f"   color mesh  : {color_mesh_path}")
    print(f"   SMPL-X params: {params_path}")
    print(f"   output root : {cfg.output_root}")

    # Reconstruct the fitted SMPL-X in exactly the same observed coordinate
    # system as v5: observed = (posed_without_transl + transl) * scale.
    full_pose, betas, scale, transl = engine.get_full_pose(raw_params)
    smplx_xpose_untranslated = (
        engine.posed_smplx_vertices(full_pose, betas).detach().cpu().numpy()
    )
    scale_np = float(torch.as_tensor(scale).detach().cpu().reshape(-1)[0])
    transl_np = (
        torch.as_tensor(transl).detach().cpu().numpy().reshape(-1, 3)[0]
    )
    smplx_observed = (
        smplx_xpose_untranslated + transl_np[None, :]
    ) * scale_np

    uv_vertices, uv_faces, uv_values = load_uv_mesh(uv_mesh_path)
    uv_values = fitted_uv_values(uv_vertices, uv_values, raw_params)
    vertices, faces, vertex_colors = load_color_mesh(color_mesh_path)
    uv = transfer_uv_to_color_vertices(uv_vertices, uv_values, vertices)
    print(f"-> loaded color mesh: vertices={len(vertices)}, faces={len(faces)}")
    print(f"-> loaded UV mesh: vertices={len(uv_vertices)}, faces={len(uv_faces)}")

    (
        weights,
        smplx_vertex_indices,
        uv_barycentric,
        uv_distances,
        spatial_distances,
        uv_corresponding_points,
        uv_matched,
        uv_seam_forced_unmatched,
        uv_match_threshold,
    ) = bind_weights_by_uv(
        uv,
        vertices,
        faces,
        engine.smplx_vt,
        engine.smplx_ft,
        engine.smplx_faces,
        engine.smplx_weights_np,
        uv_match_threshold=uv_match_threshold,
        uv_match_percentile=uv_match_percentile,
        use_uv_inpaint=use_uv_inpaint,
        match_distance_mode=match_distance_mode,
        smplx_observed_vertices=smplx_observed,
        uv_seam_threshold=uv_seam_threshold,
        uv_seam_rings=uv_seam_rings,
        uv_seam_region=uv_seam_region,
        uv_seam_torso_influence=uv_seam_torso_influence,
        uv_seam_min_height=uv_seam_min_height,
        uv_seam_max_height=uv_seam_max_height,
    )
    if smooth_iters > 0:
        print(f"-> smoothing skin weights: iters={smooth_iters}, alpha={smooth_alpha}")
        weights = smooth_skin_weights(weights, faces, num_iters=smooth_iters, alpha=smooth_alpha)

    export_unmatched_diagnostic(
        cfg.mesh_dir / "uv_correspondence_unmatched_red.obj",
        vertices,
        faces,
        uv_matched,
    )
    export_unmatched_diagnostic(
        cfg.mesh_dir / "uv_seam_forced_unmatched_red.obj",
        vertices,
        faces,
        ~uv_seam_forced_unmatched,
    )

    np.savez(
        cfg.weights_dir / f"uv_rigged_data_{input_id}.npz",
        V=vertices,
        f=faces,
        uv=uv,
        weights=weights,
        smplx_vertex_indices=smplx_vertex_indices,
        uv_barycentric=uv_barycentric,
        uv_distances=uv_distances,
        spatial_distances=spatial_distances,
        uv_corresponding_points=uv_corresponding_points,
        uv_matched=uv_matched,
        uv_seam_forced_unmatched=uv_seam_forced_unmatched,
        uv_match_threshold=uv_match_threshold,
        match_distance_mode=match_distance_mode,
        use_uv_inpaint=use_uv_inpaint,
        uv_seam_threshold=uv_seam_threshold,
        uv_seam_rings=uv_seam_rings,
        uv_seam_region=uv_seam_region,
        uv_seam_torso_influence=uv_seam_torso_influence,
        uv_seam_min_height=uv_seam_min_height,
        uv_seam_max_height=uv_seam_max_height,
    )

    current_transforms, _ = engine.compute_lbs_matrices(full_pose, betas)

    smplx_tpose = engine.shaped_smplx_vertices(betas)[0].detach().cpu().numpy()
    smplx_xpose = smplx_xpose_untranslated
    export_mesh(cfg.mesh_dir / "uv_smplx_tpose.obj", smplx_tpose, engine.smplx_faces)
    export_mesh(cfg.mesh_dir / "uv_smplx_xpose.obj", smplx_xpose, engine.smplx_faces)

    v_obs = engine.to_tensor(vertices)
    w_obs = engine.to_tensor(weights)
    v_centered = (v_obs / (scale + 1e-8)) - transl
    export_mesh(cfg.mesh_dir / "uv_xpose.obj", v_centered.detach().cpu().numpy(), faces, vertex_colors)

    use_spread = tpose_repair == "poisson" and not legacy_tpose_repair
    if use_spread:
        centered_np = v_centered.detach().cpu().numpy()
        weights, filled_weights = _valid_weights(centered_np, weights)
        v_tpose_np = _inverse_lbs(centered_np, weights, current_transforms)
        v_tpose = engine.to_tensor(v_tpose_np)
    else:
        v_tpose = engine.apply_lbs(v_centered, w_obs, current_transforms, inverse=True)
        v_tpose_np = v_tpose.detach().cpu().numpy()
    export_mesh(cfg.mesh_dir / "uv_tpose.obj", v_tpose_np, faces, vertex_colors)

    if tpose_repair == "poisson":
        # Imported lazily to avoid a module-level cycle: new_animate_double
        # reuses this module's motion loader and renderer.
        from new_animate_double import (
            extract_outer_layer_for_poisson,
            remove_small_surface_components,
            remove_stretched_long_edge_faces,
            screened_poisson_reconstruct,
        )

        reference_vertices = v_centered.detach().cpu().numpy()
        repair_vertices, repair_body = v_tpose_np, smplx_tpose
        pose_report = {"repair_pose": "tpose", "hands": {"applied": False}}
        if use_spread:
            print("-> Surface repair in fitted leg pose with T-pose upper body")
            repair_vertices, repair_body, leg_transforms = _leg_repair_pose(
                engine, v_tpose_np, weights, full_pose, betas
            )
            pose_report.update(
                repair_pose="fitted_legs",
                filled_weights=filled_weights,
                lower_cross_before=_lower_cross_faces(v_tpose_np, faces, weights),
            )
        clean_v, clean_f, kept_ids, removed_face_mask, repair_stats = (
            remove_stretched_long_edge_faces(
                reference_vertices,
                repair_vertices,
                faces,
                skinning_weights=weights,
                stretch_threshold=repair_stretch_threshold,
                long_edge_factor=repair_long_edge_factor,
                cleanup_rings=repair_cleanup_rings,
                contact_only=not repair_global_cleanup,
                contact_weight_threshold=repair_contact_weight_threshold,
            )
        )
        clean_weights = weights[kept_ids]
        clean_colors = (
            vertex_colors[kept_ids] if vertex_colors is not None else None
        )
        clean_uv = uv[kept_ids]
        export_mesh(
            cfg.mesh_dir / "uv_tpose_clean.obj",
            _inverse_lbs(clean_v, clean_weights, leg_transforms) if use_spread else clean_v,
            clean_f,
            clean_colors,
        )

        poisson_v = clean_v
        poisson_f = clean_f
        source_weights = clean_weights
        source_colors = clean_colors
        source_uv = clean_uv
        if not poisson_use_all_layers:
            (
                poisson_v,
                poisson_f,
                poisson_vertex_ids,
            ) = extract_outer_layer_for_poisson(
                clean_v,
                clean_f,
                repair_body,
                engine.smplx_faces,
                normal_alignment_threshold=poisson_outer_normal_threshold,
            )
            source_weights = clean_weights[poisson_vertex_ids]
            source_colors = (
                clean_colors[poisson_vertex_ids]
                if clean_colors is not None else None
            )
            source_uv = clean_uv[poisson_vertex_ids]

        repaired_v, repaired_f = screened_poisson_reconstruct(
            poisson_v,
            poisson_f,
            depth=poisson_depth,
            scale=poisson_scale,
            max_points=poisson_max_points,
        )
        repaired_v, repaired_f = remove_small_surface_components(
            repaired_v,
            repaired_f,
            min_relative_area=poisson_min_component_area_ratio,
        )
        (
            repaired_weights,
            repaired_colors,
            repaired_uv,
            repaired_weight_anchors,
            repaired_source_distance,
        ) = transfer_repaired_attributes_with_inpainting(
            poisson_v,
            poisson_f,
            source_weights,
            source_colors,
            source_uv,
            repaired_v,
            repaired_f,
            anchor_edge_factor=repair_weight_anchor_edge_factor,
            anchor_normal_angle=repair_weight_normal_angle,
            inpaint_iterations=repair_weight_inpaint_iterations,
            inpaint_alpha=repair_weight_inpaint_alpha,
        )
        if poisson_preserve_hands:
            # Keep a diagnostic of the pure Poisson result.  The final
            # uv_tpose_repaired.obj below contains the restored source hands.
            export_mesh(
                cfg.mesh_dir / "uv_tpose_repaired_poisson.obj",
                _inverse_lbs(repaired_v, repaired_weights, leg_transforms)
                if use_spread else repaired_v,
                repaired_f,
                repaired_colors,
            )
            (
                repaired_v,
                repaired_f,
                repaired_weights,
                repaired_colors,
                repaired_uv,
                repaired_weight_anchors,
                repaired_source_distance,
            ) = preserve_original_hands_after_poisson(
                clean_v,
                clean_f,
                clean_weights,
                clean_colors,
                clean_uv,
                repaired_v,
                repaired_f,
                repaired_weights,
                repaired_colors,
                repaired_uv,
                repaired_weight_anchors,
                repaired_source_distance,
                source_threshold=hand_preserve_source_threshold,
                poisson_threshold=hand_preserve_poisson_threshold,
            )
        if use_spread:
            # Original hands have been restored. Return to rest before fixing fingers.
            repaired_v = _inverse_lbs(repaired_v, repaired_weights, leg_transforms)
            repaired_v, pose_report["hands"] = _correct_hand_rest_pose(
                engine, repaired_v, repaired_weights, raw_params, current_transforms, betas
            )
            pose_report["lower_cross_after"] = _lower_cross_faces(
                repaired_v, repaired_f, repaired_weights
            )
            print("-> Rest-pose correction:", pose_report)
        export_mesh(
            cfg.mesh_dir / "uv_tpose_repaired.obj",
            repaired_v,
            repaired_f,
            repaired_colors,
        )
        export_unmatched_diagnostic(
            cfg.mesh_dir / "uv_repair_weight_inpaint_red.obj",
            repaired_v,
            repaired_f,
            repaired_weight_anchors,
        )
        repaired_data_path = (
            cfg.weights_dir / f"uv_repaired_rigged_data_{input_id}.npz"
        )
        np.savez_compressed(
            repaired_data_path,
            V=np.asarray(repaired_v, dtype=np.float32),
            f=np.asarray(repaired_f, dtype=np.int64),
            uv=np.asarray(repaired_uv, dtype=np.float32),
            weights=np.asarray(repaired_weights, dtype=np.float32),
            colors=repaired_colors,
            weight_anchors=repaired_weight_anchors,
            source_distance=repaired_source_distance.astype(np.float32),
            coordinate_space=np.asarray("tpose"),
            removed_tpose_face_count=np.asarray(
                removed_face_mask.sum(), dtype=np.int64
            ),
        )
        repair_report = {
            **repair_stats,
            "repair_method": "poisson",
            **pose_report,
            "repaired_vertices": int(len(repaired_v)),
            "repaired_faces": int(len(repaired_f)),
            "poisson_depth": int(poisson_depth),
            "poisson_scale": float(poisson_scale),
            "poisson_max_points": int(poisson_max_points),
            "poisson_outer_only": bool(not poisson_use_all_layers),
            "poisson_preserve_hands": bool(poisson_preserve_hands),
            "hand_preserve_source_threshold": float(
                hand_preserve_source_threshold
            ),
            "hand_preserve_poisson_threshold": float(
                hand_preserve_poisson_threshold
            ),
            "weight_anchor_count": int(repaired_weight_anchors.sum()),
            "weight_inpaint_count": int((~repaired_weight_anchors).sum()),
            "weight_anchor_edge_factor": float(
                repair_weight_anchor_edge_factor
            ),
            "weight_anchor_normal_angle": float(repair_weight_normal_angle),
            "weight_inpaint_iterations": int(
                repair_weight_inpaint_iterations
            ),
            "weight_inpaint_alpha": float(repair_weight_inpaint_alpha),
        }
        (cfg.mesh_dir / "uv_tpose_repair_report.json").write_text(
            json.dumps(repair_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"-> saved repaired rig data: {repaired_data_path}")

        v_tpose = engine.to_tensor(repaired_v)
        w_obs = engine.to_tensor(repaired_weights)
        faces = repaired_f
        vertex_colors = repaired_colors
        uv = repaired_uv

    if repair_only:
        print(f"-> Saved semantic UV binding and diagnostics under {cfg.output_root}")
        return

    if video_path is None:
        if mesh_directory is not None:
            video_path = cfg.output_root / f"{motion_path.stem}.mp4"
        elif motion_video:
            video_path = cfg.output_root / f"{Path(motion_video).stem}.mp4"
        else:
            video_path = cfg.output_root / f"{input_id}_amass.mp4"
    video_path = Path(video_path).expanduser()
    video_path.parent.mkdir(parents=True, exist_ok=True)
    driven_output_dir = (
        Path(driven_mesh_output_dir).expanduser()
        if driven_mesh_output_dir else cfg.output_root / "driven_frames"
    )
    animate_and_render(
        engine=engine,
        v_tpose=v_tpose,
        weights=w_obs,
        faces=faces,
        vertex_colors=vertex_colors,
        betas=betas,
        # Cache a video fit beside all subject result folders so the same
        # target video can drive many identities without running LHM again.
        output_root=cfg.output_root.parent,
        amass_path=amass_path,
        motion_video=motion_video,
        video_path=video_path,
        start_frame=start_frame,
        end_frame=end_frame,
        frame_stride=frame_stride,
        output_fps=output_fps,
        width=render_width,
        height=render_height,
        camera_distance=camera_distance,
        camera_zoom=camera_zoom,
        lhm_root=lhm_root,
        lhm_model_path=lhm_model_path,
        lhm_fitting_steps=lhm_fitting_steps,
        lhm_kp_mode=lhm_kp_mode,
        visualize_motion_fit=visualize_motion_fit,
        motion_data=motion_data,
        driven_mesh_dir=driven_output_dir if save_driven_meshes else None,
        driven_mesh_interval=driven_mesh_interval,
        amass_camera_mode=amass_camera_mode,
    )
    comparison_path = None
    if save_driven_meshes or render_frame_comparison:
        # Lazy import avoids animate_double <-> animate_uv import recursion at
        # module initialization while reusing exactly the same camera/render
        # implementation as new_animate_double.
        from animate_double import render_frame_front_comparisons

        comparison_output_dir = (
            Path(driven_mesh_output_dir).expanduser()
            if driven_mesh_output_dir else cfg.output_root
        )
        comparison_path = render_frame_front_comparisons(
            engine=engine,
            v_tpose=v_tpose,
            weights=w_obs,
            faces=faces,
            vertex_colors=vertex_colors,
            betas=betas,
            motion_data=motion_data,
            output_dir=comparison_output_dir,
            interval=driven_mesh_interval,
            camera_distance=camera_distance,
            camera_zoom=camera_zoom,
            video_motion=bool(motion_video),
            amass_camera_mode=amass_camera_mode,
            image_width=comparison_image_size or render_width,
            image_height=comparison_image_size or render_height,
            tile_size=comparison_tile_size,
            columns=comparison_columns,
            save_sheet=comparison_sheet,
        )
    print(f"-> saved animation to {video_path}")
    if comparison_path is not None:
        print(f"-> saved rendered frame images to {comparison_output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Bind a mesh using semantic UVs. Supply an AMASS file or video "
            "for animation, or use --repair-only to export a rig."
        )
    )
    parser.add_argument(
        "mesh_directory",
        nargs="?",
        help=(
            "Character mesh directory, for example outputs/person. "
            "Automatically locates the color/UV meshes and "
            "../smplx/<ID>/optimized_params.pkl, then writes to results/<motion-name>/."
        ),
    )
    parser.add_argument(
        "motion_source",
        nargs="?",
        help="Motion file: .npz for AMASS or a common video format for video motion.",
    )
    parser.add_argument("--input-id", default=None)
    parser.add_argument("--uv-mesh", default=None, help="Mesh whose vertex color R/G stores nearest SMPL-X UV.")
    parser.add_argument("--color-mesh", default=None, help="Actual mesh to animate and export.")
    parser.add_argument("--params-path", default=None, help="Fitted SMPL-X optimized_params.pkl; overrides the input-folder default.")
    motion_group = parser.add_mutually_exclusive_group(required=False)
    motion_group.add_argument("--amass-path", help="AMASS stageii.npz motion file.")
    motion_group.add_argument(
        "--motion-video",
        help="Arbitrary target-motion video fitted to SMPL-X by LHM.",
    )
    parser.add_argument("--lhm-root", default=None)
    parser.add_argument(
        "--lhm-model-path",
        default=None,
        help="LHM human_model_files directory; defaults below --lhm-root.",
    )
    parser.add_argument(
        "--lhm-fitting-steps",
        type=int,
        nargs=2,
        metavar=("STAGE1", "STAGE2"),
        default=[30, 50],
        help="TemporalSMPLify optimization steps for its two stages.",
    )
    parser.add_argument("--lhm-kp-mode", default="vitpose")
    parser.add_argument(
        "--visualize-motion-fit",
        action="store_true",
        help="Also save LHM's SMPL-X fitting visualization.",
    )
    parser.add_argument(
        "--video-path", "--output-video", dest="video_path",
        default=None, help="Output MP4 path.",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--output-fps", type=float, default=None, help="Defaults to source-motion FPS divided by frame stride.")
    parser.add_argument("--render-width", type=int, default=800)
    parser.add_argument("--render-height", type=int, default=800)
    parser.add_argument("--camera-distance", type=float, default=3.5)
    parser.add_argument("--camera-zoom", type=float, default=1.7)
    parser.add_argument(
        "--amass-camera-mode",
        choices=("first-frame-front", "fixed-x", "follow-root"),
        default="first-frame-front",
    )
    parser.add_argument("--input-folder", default=".")
    parser.add_argument("--output-folder", default=None)
    parser.add_argument("--model-path", default=str(DEFAULT_SMPLX_MODELS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-driven-meshes", action="store_true")
    parser.add_argument(
        "--render-frame-comparison",
        action="store_true",
        help="Save SMPL-X and driven-mesh PNGs at the configured frame interval.",
    )
    parser.add_argument("--driven-mesh-interval", type=int, default=100)
    parser.add_argument("--driven-mesh-output-dir", default=None)
    parser.add_argument("--comparison-image-size", type=int, default=1600)
    parser.add_argument("--comparison-tile-size", type=int, default=256)
    parser.add_argument("--comparison-columns", type=int, default=8)
    parser.add_argument("--comparison-sheet", action="store_true")
    parser.add_argument("--smooth-iters", type=int, default=5, help="Extra topology smoothing iterations after UV inpaint/smooth.")
    parser.add_argument("--smooth-alpha", type=float, default=0.5, help="Weight smoothing blend strength.")
    parser.add_argument(
        "--match-distance-mode",
        choices=("uv", "3d"),
        default="3d",
        help=(
            "Reliability test for UV binding: 'uv' uses distance in the UV "
            "atlas; '3d' uses distance to the UV-corresponding fitted SMPL-X "
            "surface point in the original pose."
        ),
    )  
    parser.add_argument(
        "--uv-match-threshold",
        type=float,
        default=None,
        help=(  
            "Absolute reliable-match threshold in the selected distance mode. "
            "Despite the legacy option name, this is a 3D distance when "
            "--match-distance-mode 3d. If omitted, use the percentile."
        ),
    )
    parser.add_argument(
        "--uv-match-percentile",
        type=float,
        default=90.0,
        help="Auto threshold percentile in the selected distance mode.",
    )
    parser.add_argument("--no-uv-inpaint", action="store_true", help="Skip inpaint/smooth for unmatched UV-bound weights.")
    parser.add_argument(
        "--uv-seam-threshold",
        type=float,
        default=0.05,
        help="UV jump across a target-mesh edge that marks it as a seam; <=0 disables.",
    )
    parser.add_argument(
        "--uv-seam-rings",
        type=int,
        default=1,
        help="Topology rings around UV seams that are forced to unmatched.",
    )
    parser.add_argument(
        "--uv-seam-region",
        choices=("torso", "all"),
        default="torso",
        help="Restrict forced-unmatched UV seams to torso or apply to the full body.",
    )
    parser.add_argument(
        "--uv-seam-torso-influence",
        type=float,
        default=0.5,
        help="Minimum summed torso-joint skin influence for torso seam rejection.",
    )
    parser.add_argument(
        "--uv-seam-min-height",
        type=float,
        default=0.30,
        help="Minimum normalized body height for torso seam rejection.",
    )
    parser.add_argument(
        "--uv-seam-max-height",
        type=float,
        default=0.82,
        help="Maximum normalized body height for torso seam rejection.",
    )
    repair = parser.add_argument_group("T-pose stretched-face Poisson repair")
    repair.add_argument(
        "--tpose-repair",
        choices=("none", "poisson"),
        default="poisson",
        help=(
            "Poisson uses fitted leg rotations during reconstruction and "
            "corrects the hand rest pose. Use none to skip both repairs."
        ),
    )
    repair.add_argument(
        "--legacy-tpose-repair", action="store_true",
        help="Run the original Poisson repair in T-pose without fitted hand correction.",
    )
    repair.add_argument("--repair-stretch-threshold", type=float, default=3.0)
    repair.add_argument("--repair-long-edge-factor", type=float, default=8.0)
    repair.add_argument("--repair-cleanup-rings", type=int, default=3)
    repair.add_argument(
        "--repair-contact-weight-threshold", type=float, default=0.15
    )
    repair.add_argument(
        "--repair-global-cleanup",
        action="store_true",
        help="Remove stretched faces globally instead of torso/arm contact only.",
    )
    repair.add_argument("--poisson-depth", type=int, default=10)
    repair.add_argument("--poisson-scale", type=float, default=1.1)
    repair.add_argument("--poisson-max-points", type=int, default=300000)
    repair.add_argument("--poisson-use-all-layers", action="store_true")
    repair.add_argument(
        "--poisson-outer-normal-threshold", type=float, default=-0.1
    )
    repair.add_argument(
        "--poisson-min-component-area-ratio", type=float, default=0.005
    )
    hand_preservation = repair.add_mutually_exclusive_group()
    hand_preservation.add_argument(
        "--poisson-preserve-hands",
        dest="poisson_preserve_hands",
        action="store_true",
        help=(
            "After Poisson reconstruction, replace reconstructed hands with the "
            "original pre-cleanup hand and wrist geometry. This is the default."
        ),
    )
    hand_preservation.add_argument(
        "--no-poisson-preserve-hands",
        dest="poisson_preserve_hands",
        action="store_false",
        help="Keep the globally reconstructed Poisson hands, which may close finger gaps.",
    )
    parser.set_defaults(poisson_preserve_hands=True)
    repair.add_argument(
        "--hand-preserve-source-threshold",
        type=float,
        default=0.02,
        help="Minimum hand skinning weight for restoring original hand/wrist faces (default: 0.02).",
    )
    repair.add_argument(
        "--hand-preserve-poisson-threshold",
        type=float,
        default=0.10,
        help="Minimum hand skinning weight for removing Poisson hand faces (default: 0.10).",
    )
    repair.add_argument(
        "--repair-weight-anchor-edge-factor",
        type=float,
        default=2.0,
        help=(
            "A repaired vertex is a fixed weight anchor when its source-surface "
            "distance is at most this multiple of the median source edge."
        ),
    )
    repair.add_argument(
        "--repair-weight-normal-angle",
        type=float,
        default=60.0,
        help="Maximum source/repaired normal angle for fixed weight anchors.",
    )
    repair.add_argument(
        "--repair-weight-inpaint-iterations",
        type=int,
        default=30,
        help="Topology-weight diffusion iterations for non-anchor vertices.",
    )
    repair.add_argument(
        "--repair-weight-inpaint-alpha",
        type=float,
        default=1.0,
        help="Per-iteration topology diffusion strength in [0,1].",
    )
    repair.add_argument(
        "--repair-only",
        action="store_true",
        help="Export binding and diagnostics without loading a motion or rendering.",
    )
    args = parser.parse_args()
    if args.motion_source:
        if args.amass_path or args.motion_video:
            parser.error(
                "Do not combine positional motion_source with --amass-path "
                "or --motion-video"
            )
        suffix = Path(args.motion_source).suffix.lower()
        if suffix == ".npz":
            args.amass_path = args.motion_source
        elif suffix in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
            args.motion_video = args.motion_source
        else:
            parser.error(
                "Cannot infer motion type: use an AMASS .npz or a common "
                "video extension"
            )
    if not args.repair_only and not (args.amass_path or args.motion_video):
        parser.error(
            "Specify exactly one positional motion file, --amass-path, "
            "or --motion-video"
        )
    if args.legacy_tpose_repair and args.tpose_repair != "poisson":
        parser.error("--legacy-tpose-repair requires --tpose-repair poisson")
    if args.mesh_directory is None and args.input_id is None:
        parser.error("Specify mesh_directory or --input-id")
    if args.camera_zoom <= 0:
        parser.error("--camera-zoom must be positive")
    if args.driven_mesh_interval < 1:
        parser.error("--driven-mesh-interval must be positive")
    if args.comparison_image_size < 1:
        parser.error("--comparison-image-size must be positive")
    if args.comparison_tile_size < 1 or args.comparison_columns < 1:
        parser.error("comparison tile size and columns must be positive")
    if args.repair_stretch_threshold < 0:
        parser.error("--repair-stretch-threshold must be non-negative")
    if args.repair_long_edge_factor < 0:
        parser.error("--repair-long-edge-factor must be non-negative")
    if args.repair_cleanup_rings < 0:
        parser.error("--repair-cleanup-rings must be non-negative")
    if not 0.0 <= args.repair_contact_weight_threshold <= 0.5:
        parser.error("--repair-contact-weight-threshold must be in [0,0.5]")
    if args.poisson_depth < 1:
        parser.error("--poisson-depth must be positive")
    if args.poisson_scale <= 1.0:
        parser.error("--poisson-scale must be greater than 1")
    if args.poisson_max_points < 0:
        parser.error("--poisson-max-points must be non-negative")
    if not -1.0 <= args.poisson_outer_normal_threshold <= 1.0:
        parser.error("--poisson-outer-normal-threshold must be in [-1,1]")
    if not 0.0 <= args.poisson_min_component_area_ratio < 1.0:
        parser.error("--poisson-min-component-area-ratio must be in [0,1)")
    if not 0.0 <= args.hand_preserve_source_threshold <= 1.0:
        parser.error("--hand-preserve-source-threshold must be in [0,1]")
    if not 0.0 <= args.hand_preserve_poisson_threshold <= 1.0:
        parser.error("--hand-preserve-poisson-threshold must be in [0,1]")
    if (
        args.poisson_preserve_hands
        and args.hand_preserve_source_threshold
        >= args.hand_preserve_poisson_threshold
    ):
        parser.error(
            "--hand-preserve-source-threshold must be smaller than "
            "--hand-preserve-poisson-threshold"
        )
    if args.repair_weight_anchor_edge_factor <= 0:
        parser.error("--repair-weight-anchor-edge-factor must be positive")
    if not 0.0 <= args.repair_weight_normal_angle <= 180.0:
        parser.error("--repair-weight-normal-angle must be in [0,180]")
    if args.repair_weight_inpaint_iterations < 0:
        parser.error("--repair-weight-inpaint-iterations must be non-negative")
    if not 0.0 <= args.repair_weight_inpaint_alpha <= 1.0:
        parser.error("--repair-weight-inpaint-alpha must be in [0,1]")
    return args


if __name__ == "__main__":
    args = parse_args()
    run_animation_pipeline(
        input_id=args.input_id,
        mesh_directory=args.mesh_directory,
        uv_mesh_path=args.uv_mesh,
        color_mesh_path=args.color_mesh,
        params_path=args.params_path,
        amass_path=args.amass_path,
        motion_video=args.motion_video,
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        model_path=args.model_path,
        device=args.device,
        smooth_iters=args.smooth_iters,
        smooth_alpha=args.smooth_alpha,
        uv_match_threshold=args.uv_match_threshold,
        uv_match_percentile=args.uv_match_percentile,
        use_uv_inpaint=not args.no_uv_inpaint,
        match_distance_mode=args.match_distance_mode,
        video_path=args.video_path,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        frame_stride=args.frame_stride,
        output_fps=args.output_fps,
        render_width=args.render_width,
        render_height=args.render_height,
        camera_distance=args.camera_distance,
        camera_zoom=args.camera_zoom,
        amass_camera_mode=args.amass_camera_mode,
        lhm_root=args.lhm_root,
        lhm_model_path=args.lhm_model_path,
        lhm_fitting_steps=args.lhm_fitting_steps,
        lhm_kp_mode=args.lhm_kp_mode,
        visualize_motion_fit=args.visualize_motion_fit,
        uv_seam_threshold=args.uv_seam_threshold,
        uv_seam_rings=args.uv_seam_rings,
        uv_seam_region=args.uv_seam_region,
        uv_seam_torso_influence=args.uv_seam_torso_influence,
        uv_seam_min_height=args.uv_seam_min_height,
        uv_seam_max_height=args.uv_seam_max_height,
        tpose_repair=args.tpose_repair,
        legacy_tpose_repair=args.legacy_tpose_repair,
        repair_stretch_threshold=args.repair_stretch_threshold,
        repair_long_edge_factor=args.repair_long_edge_factor,
        repair_cleanup_rings=args.repair_cleanup_rings,
        repair_contact_weight_threshold=args.repair_contact_weight_threshold,
        repair_global_cleanup=args.repair_global_cleanup,
        poisson_depth=args.poisson_depth,
        poisson_scale=args.poisson_scale,
        poisson_max_points=args.poisson_max_points,
        poisson_use_all_layers=args.poisson_use_all_layers,
        poisson_outer_normal_threshold=args.poisson_outer_normal_threshold,
        poisson_min_component_area_ratio=(
            args.poisson_min_component_area_ratio
        ),
        poisson_preserve_hands=args.poisson_preserve_hands,
        hand_preserve_source_threshold=(
            args.hand_preserve_source_threshold
        ),
        hand_preserve_poisson_threshold=(
            args.hand_preserve_poisson_threshold
        ),
        repair_weight_anchor_edge_factor=(
            args.repair_weight_anchor_edge_factor
        ),
        repair_weight_normal_angle=args.repair_weight_normal_angle,
        repair_weight_inpaint_iterations=(
            args.repair_weight_inpaint_iterations
        ),
        repair_weight_inpaint_alpha=args.repair_weight_inpaint_alpha,
        repair_only=args.repair_only,
        save_driven_meshes=args.save_driven_meshes,
        render_frame_comparison=args.render_frame_comparison,
        driven_mesh_interval=args.driven_mesh_interval,
        driven_mesh_output_dir=args.driven_mesh_output_dir,
        comparison_image_size=args.comparison_image_size,
        comparison_tile_size=args.comparison_tile_size,
        comparison_columns=args.comparison_columns,
        comparison_sheet=args.comparison_sheet,
    )

# python data_toolkit/RobustSkinWeightsTransferCode/animate_uv.py outputs/person motions/example_stageii.npz
