"""
Drive a closed double-layer remesh with consistent inner/outer skin weights.

Unlike adding real triangles, this script creates virtual topology bridges only
in the weight-propagation graph.  The rendered mesh topology is left unchanged.
"""
import argparse
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import igl
import numpy as np
import scipy.sparse as sp
import torch
import trimesh
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

from animate import MeshRepair, SMPLXEngine
from animate_uv import (
    animate_and_render,
    load_motion_source,
    look_at,
    vertex_colors_srgb_to_linear,
)
from src.utils import find_closest_point_on_surface, interpolate_attribute_from_bary


def normalize_rows(values):
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    sums = values.sum(axis=1, keepdims=True)
    bad = sums[:, 0] < 1e-12
    if np.any(bad):
        values[bad, 0] = 1.0
        sums = values.sum(axis=1, keepdims=True)
    return values / sums


def unique_mesh_edges(faces):
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0
    )
    edges.sort(axis=1)
    return np.unique(edges, axis=0)


def edge_keys(edges, vertex_count):
    return edges[:, 0].astype(np.int64) * np.int64(vertex_count) + edges[:, 1]


def values_in_sorted(values, sorted_values):
    positions = np.searchsorted(sorted_values, values)
    result = np.zeros(values.shape, dtype=bool)
    valid = positions < len(sorted_values)
    result[valid] = sorted_values[positions[valid]] == values[valid]
    return result


def safe_vertex_normals(vertices, faces):
    normals = np.asarray(igl.per_vertex_normals(vertices, faces), dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = np.isfinite(lengths[:, 0]) & (lengths[:, 0] > 1e-12)
    normals[valid] /= lengths[valid]
    normals[~valid] = 0.0
    return normals, valid


def project_raw_weights(source_v, source_f, source_w, target_v, target_f,
                        distance_fraction, normal_angle):
    source_n, _ = safe_vertex_normals(source_v, source_f)
    target_n, target_normal_valid = safe_vertex_normals(target_v, target_f)
    sqr_d, face_ids, closest, bary = find_closest_point_on_surface(
        target_v, source_v, source_f
    )
    weights = interpolate_attribute_from_bary(source_w, bary, face_ids, source_f)
    projected_n = interpolate_attribute_from_bary(source_n, bary, face_ids, source_f)
    projected_len = np.linalg.norm(projected_n, axis=1)
    valid_projected = np.isfinite(projected_len) & (projected_len > 1e-12)
    projected_n[valid_projected] /= projected_len[valid_projected, None]
    projected_n[~valid_projected] = 0.0

    dots = np.einsum("ij,ij->i", projected_n, target_n)
    angles = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    diag = float(igl.bounding_box_diagonal(target_v))
    max_distance = distance_fraction * diag
    matched = (
        (sqr_d <= max_distance ** 2)
        & (angles <= normal_angle)
        & valid_projected
        & target_normal_valid
    )
    return normalize_rows(weights), matched, np.sqrt(np.maximum(sqr_d, 0.0)), target_n


def find_virtual_bridges(vertices, faces, normals, max_distance, min_distance,
                         k, normal_angle, normal_alignment, batch_size=50000):
    """Find mutual inner/outer correspondences without changing mesh faces."""
    vertex_count = len(vertices)
    mesh_edges = unique_mesh_edges(faces)
    topology_keys = np.sort(edge_keys(mesh_edges, vertex_count))
    tree = cKDTree(vertices)
    cos_normal = np.cos(np.radians(normal_angle))
    best = np.full(vertex_count, -1, dtype=np.int64)
    best_distance = np.full(vertex_count, np.inf, dtype=np.float64)

    query_k = min(max(k + 1, 2), vertex_count)
    for start in range(0, vertex_count, batch_size):
        stop = min(start + batch_size, vertex_count)
        query_ids = np.arange(start, stop, dtype=np.int64)
        distances, candidates = tree.query(vertices[start:stop], k=query_k)
        if query_k == 1:
            distances = distances[:, None]
            candidates = candidates[:, None]
        candidates = candidates[:, 1:]
        distances = distances[:, 1:]
        src = np.broadcast_to(query_ids[:, None], candidates.shape)

        lo = np.minimum(src, candidates)
        hi = np.maximum(src, candidates)
        keys = lo * np.int64(vertex_count) + hi
        not_topological = ~values_in_sorted(keys, topology_keys)

        delta = vertices[candidates] - vertices[src]
        delta_len = np.linalg.norm(delta, axis=2)
        direction = delta / np.maximum(delta_len[..., None], 1e-12)
        normal_agreement = np.abs(
            np.einsum("ijk,ijk->ij", normals[src], normals[candidates])
        )
        axis_src = np.abs(np.einsum("ijk,ijk->ij", direction, normals[src]))
        axis_dst = np.abs(np.einsum("ijk,ijk->ij", direction, normals[candidates]))
        valid = (
            not_topological
            & (distances >= min_distance)
            & (distances <= max_distance)
            & (normal_agreement >= cos_normal)
            & (axis_src >= normal_alignment)
            & (axis_dst >= normal_alignment)
        )
        scored = np.where(valid, distances, np.inf)
        col = np.argmin(scored, axis=1)
        row = np.arange(stop - start)
        selected_distance = scored[row, col]
        good = np.isfinite(selected_distance)
        best[query_ids[good]] = candidates[row[good], col[good]]
        best_distance[query_ids[good]] = selected_distance[good]

    ids = np.arange(vertex_count, dtype=np.int64)
    has_candidate = best >= 0
    mutual = np.zeros(vertex_count, dtype=bool)
    mutual[has_candidate] = best[best[has_candidate]] == ids[has_candidate]
    left = ids[mutual]
    right = best[mutual]
    keep = left < right
    pairs = np.column_stack((left[keep], right[keep]))
    distances = best_distance[left[keep]]
    return pairs, distances


def build_augmented_adjacency(vertex_count, faces, pairs, bridge_weight):
    edges = unique_mesh_edges(faces)
    row = np.concatenate((edges[:, 0], edges[:, 1]))
    col = np.concatenate((edges[:, 1], edges[:, 0]))
    data = np.ones(len(row), dtype=np.float64)
    if len(pairs):
        row = np.concatenate((row, pairs[:, 0], pairs[:, 1]))
        col = np.concatenate((col, pairs[:, 1], pairs[:, 0]))
        data = np.concatenate(
            (data, np.full(2 * len(pairs), bridge_weight, dtype=np.float64))
        )
    adjacency = sp.coo_matrix(
        (data, (row, col)), shape=(vertex_count, vertex_count)
    ).tocsr()
    adjacency.sum_duplicates()
    return adjacency


def nearest_anchor_initialization(adjacency, weights, matched):
    anchors = np.flatnonzero(matched)
    if len(anchors) == 0:
        raise RuntimeError("No reliable SMPL-X anchors were found.")
    # A virtual super-node gives an efficient multi-source topological BFS.
    n = adjacency.shape[0]
    row = np.concatenate((adjacency.nonzero()[0], anchors, np.full(len(anchors), n)))
    col = np.concatenate((adjacency.nonzero()[1], np.full(len(anchors), n), anchors))
    data = np.ones(len(row), dtype=np.uint8)
    graph = sp.csr_matrix((data, (row, col)), shape=(n + 1, n + 1))
    order, predecessors = breadth_first_order(
        graph, i_start=n, directed=False, return_predecessors=True
    )
    owner = np.full(n, -1, dtype=np.int64)
    for vertex in order[1:]:
        parent = predecessors[vertex]
        owner[vertex] = vertex if matched[vertex] else owner[parent]
    output = weights.copy()
    fill = (~matched) & (owner >= 0)
    output[fill] = weights[owner[fill]]
    isolated = np.count_nonzero((~matched) & (owner < 0))
    if isolated:
        print(f"[Warning] {isolated} isolated vertices cannot reach an anchor; keeping raw weights")
    return normalize_rows(output)


def diffuse_weights(adjacency, initial, anchor_weights, matched, iterations, alpha):
    result = initial.copy()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    valid = degree > 1e-12
    for _ in range(iterations):
        average = result.copy()
        average[valid] = adjacency.dot(result)[valid] / degree[valid, None]
        result[~matched] = (
            (1.0 - alpha) * result[~matched] + alpha * average[~matched]
        )
        result[matched] = anchor_weights[matched]
        result = normalize_rows(result)
    return result


def bind_double_layer(source_v, source_f, source_w, target_v, target_f, args):
    raw, matched, source_distance, target_n = project_raw_weights(
        source_v, source_f, source_w, target_v, target_f,
        args.match_distance, args.normal_angle_threshold,
    )
    diag = float(igl.bounding_box_diagonal(target_v))
    pairs, pair_distance = find_virtual_bridges(
        target_v, target_f, target_n,
        max_distance=args.layer_max_distance * diag,
        min_distance=args.layer_min_distance * diag,
        k=args.layer_k,
        normal_angle=args.layer_normal_angle,
        normal_alignment=args.layer_normal_alignment,
    )

    anchor_weights = raw.copy()
    bridge_matched = matched.copy()
    donor = np.empty(len(pairs), dtype=np.int64)
    for index, (a, b) in enumerate(pairs):
        if matched[a] and not matched[b]:
            chosen = a
        elif matched[b] and not matched[a]:
            chosen = b
        else:
            chosen = a if source_distance[a] <= source_distance[b] else b
        donor[index] = chosen
        if matched[a] or matched[b]:
            anchor_weights[a] = raw[chosen]
            anchor_weights[b] = raw[chosen]
            bridge_matched[a] = True
            bridge_matched[b] = True

    adjacency = build_augmented_adjacency(
        len(target_v), target_f, pairs, args.bridge_weight
    )
    initial = nearest_anchor_initialization(
        adjacency, anchor_weights, bridge_matched
    )
    weights = diffuse_weights(
        adjacency, initial, anchor_weights, bridge_matched,
        args.bridge_iterations, args.bridge_alpha,
    )
    if len(pairs):
        shared = 0.5 * (weights[pairs[:, 0]] + weights[pairs[:, 1]])
        weights[pairs[:, 0]] = shared
        weights[pairs[:, 1]] = shared
    weights = normalize_rows(weights)
    print(
        f"-> reliable SMPL-X anchors: {matched.sum()} / {len(matched)}\n"
        f"-> virtual topology bridges: {len(pairs)} pairs, "
        f"distance mean={pair_distance.mean() if len(pair_distance) else 0:.6f}, "
        f"max={pair_distance.max() if len(pair_distance) else 0:.6f}\n"
        f"-> anchors after bridge reconciliation: {bridge_matched.sum()} / {len(matched)}"
    )
    return weights, matched, bridge_matched, pairs, pair_distance, donor


def export_pair_debug(path, vertices, pairs, donor):
    colors = np.full((len(vertices), 4), [120, 120, 120, 255], dtype=np.uint8)
    for pair, source in zip(pairs, donor):
        recipient = pair[1] if source == pair[0] else pair[0]
        colors[source] = [0, 255, 0, 255]
        colors[recipient] = [255, 0, 0, 255]
    trimesh.points.PointCloud(vertices, colors=colors).export(path)


def export_initial_match_debug(path, vertices, matched):
    """Export target vertices accepted by the initial surface projection."""
    colors = np.full((len(vertices), 4), [120, 120, 120, 255], dtype=np.uint8)
    colors[matched] = [255, 0, 0, 255]
    trimesh.points.PointCloud(vertices, colors=colors).export(path)


def prepare_driven_mesh(source_path, converted_obj_path):
    """Return an OBJ path, converting a GLB while preserving vertex colors."""
    source_path = Path(source_path)
    suffix = source_path.suffix.lower()
    if suffix == ".obj":
        return source_path
    if suffix != ".glb":
        raise ValueError(
            f"Unsupported driven mesh format '{source_path.suffix}': "
            "expected an OBJ or GLB file"
        )

    converted_obj_path = Path(converted_obj_path)
    converted_obj_path.parent.mkdir(parents=True, exist_ok=True)
    if (
        converted_obj_path.is_file()
        and converted_obj_path.stat().st_size > 0
        and converted_obj_path.stat().st_mtime >= source_path.stat().st_mtime
    ):
        print(f"-> converted OBJ is up to date, reusing: {converted_obj_path}")
        return converted_obj_path

    print(f"-> converting driven GLB to OBJ: {source_path}")
    loaded = trimesh.load(source_path, force="scene", process=False)
    mesh = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        raise RuntimeError(f"No triangle mesh was found in driven GLB: {source_path}")

    # MeshRepair reads colors from `v x y z r g b` OBJ records. ColorVisuals
    # already carries GLB COLOR_0; TextureVisuals is sampled to vertex colors.
    if not isinstance(mesh.visual, trimesh.visual.ColorVisuals):
        mesh.visual = mesh.visual.to_color()
    mesh.export(converted_obj_path, file_type="obj", include_color=True)
    if not converted_obj_path.is_file() or converted_obj_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to create converted OBJ: {converted_obj_path}")
    print(
        f"-> converted OBJ saved: {converted_obj_path} "
        f"(vertices={len(mesh.vertices)}, faces={len(mesh.faces)})"
    )
    return converted_obj_path


def find_sample_mesh(mesh_directory, input_id):
    """Resolve <ID>_sample.glb (or OBJ fallback) inside one person folder."""
    preferred = (
        mesh_directory / f"{input_id}_sample.glb",
        mesh_directory / f"{input_id}_sample.GLB",
        mesh_directory / f"{input_id}_sample.obj",
        mesh_directory / f"{input_id}_sample.OBJ",
    )
    for path in preferred:
        if path.is_file():
            return path

    candidates = sorted(
        path
        for path in mesh_directory.iterdir()
        if path.is_file()
        and path.stem.lower().endswith("_sample")
        and path.suffix.lower() in (".glb", ".obj")
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"No <ID>_sample.glb or <ID>_sample.obj was found in {mesh_directory}"
        )
    raise RuntimeError(
        f"Multiple sample meshes were found in {mesh_directory}: "
        + ", ".join(path.name for path in candidates)
    )


def render_front_view(
    renderer,
    vertices,
    faces,
    vertex_colors,
    camera_pose,
    smooth,
    shaded=False,
):
    import pyrender

    if shaded:
        ambient = [0.25, 0.25, 0.25]
        light_intensity = 3.0
    else:
        ambient = [1.0, 1.0, 1.0]
        light_intensity = 0.0

    scene = pyrender.Scene(
        bg_color=[1.0, 1.0, 1.0, 1.0],
        ambient_light=ambient,
    )
    scene.add(
        pyrender.PerspectiveCamera(yfov=np.pi / 3.0),
        pose=camera_pose,
    )
    scene.add(
        pyrender.DirectionalLight(
            color=np.ones(3),
            intensity=light_intensity,
        ),
        pose=camera_pose,
    )
    display_mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_colors=vertex_colors,
        process=False,
    )
    scene.add(pyrender.Mesh.from_trimesh(display_mesh, smooth=smooth))
    color, _ = renderer.render(scene)
    return color


def render_frame_front_comparisons(
    engine,
    v_tpose,
    weights,
    faces,
    vertex_colors,
    betas,
    motion_data,
    output_dir,
    interval,
    camera_distance=3.5,
    camera_zoom=1.0,
    video_motion=False,
    amass_camera_mode="first-frame-front",
    image_width=800,
    image_height=800,
    tile_size=256,
    columns=8,
    save_sheet=True,
):
    """Render frame pairs with exactly the same camera rules as the video."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import cv2
    import pyrender

    poses, translations, _ = motion_data
    valid_camera_modes = {"fixed-x", "first-frame-front", "follow-root"}
    if amass_camera_mode not in valid_camera_modes:
        raise ValueError(
            f"Unknown AMASS camera mode {amass_camera_mode!r}; expected one of "
            f"{sorted(valid_camera_modes)}"
        )
    frame_indices = list(range(0, len(poses), interval))
    if not frame_indices:
        print("[Warning] no frames selected for camera-view comparison")
        return None
    if image_width < 1 or image_height < 1:
        raise ValueError("Comparison image width and height must be positive")
    if camera_zoom <= 0:
        raise ValueError("Camera zoom must be positive")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet = None
    if save_sheet:
        block_gap = 32
        label_width = 128
        tile_width = tile_size
        tile_height = max(1, round(tile_width * image_height / image_width))
        block_height = tile_height * 2 + block_gap
        block_count = (len(frame_indices) + columns - 1) // columns
        sheet = np.full(
            (block_count * block_height, label_width + columns * tile_width, 3),
            255,
            dtype=np.uint8,
        )
    renderer = pyrender.OffscreenRenderer(image_width, image_height)
    smplx_tpose = engine.shaped_smplx_vertices(betas)[0]
    gray = np.full((len(smplx_tpose), 4), [190, 190, 190, 255], dtype=np.uint8)
    gray = vertex_colors_srgb_to_linear(gray)
    mesh_display_colors = vertex_colors_srgb_to_linear(vertex_colors)

    fixed_amass_direction = None
    fixed_amass_up = None
    if not video_motion and amass_camera_mode == "first-frame-front":
        first_transforms, _ = engine.compute_lbs_matrices(
            poses[0].reshape(1, 55, 3), betas
        )
        first_root_rotation = (
            first_transforms[0, 0, :3, :3].detach().cpu().numpy()
        )
        fixed_amass_direction = first_root_rotation @ np.array([0.0, 0.0, 1.0])
        fixed_amass_up = first_root_rotation @ np.array([0.0, 1.0, 0.0])
        fixed_amass_direction /= max(
            np.linalg.norm(fixed_amass_direction), 1e-8
        )
        fixed_amass_up /= max(np.linalg.norm(fixed_amass_up), 1e-8)

    print(
        f"-> rendering {len(frame_indices)} SMPL-X/Mesh video-camera pairs "
        f"at {image_width}x{image_height}, camera zoom {camera_zoom:g}x "
        f"to {output_dir}"
    )
    try:
        with torch.no_grad():
            for item_index, frame_index in enumerate(frame_indices):
                transforms, _ = engine.compute_lbs_matrices(
                    poses[frame_index].reshape(1, 55, 3), betas
                )
                translation = translations[frame_index].reshape(1, 3)
                posed_mesh = engine.apply_lbs(
                    v_tpose, weights, transforms
                ) + translation
                posed_smplx = engine.apply_lbs(
                    smplx_tpose, engine.smplx_weights, transforms
                ) + translation
                mesh_vertices = posed_mesh.detach().cpu().numpy()
                smplx_vertices = posed_smplx.detach().cpu().numpy()

                # These values deliberately match animate_and_render(): the
                # driven mesh controls framing, and both comparison rows reuse
                # the resulting camera pose without fitting their own view.
                center = mesh_vertices.mean(axis=0)
                extent = np.linalg.norm(np.ptp(mesh_vertices, axis=0))
                view_distance = max(camera_distance / camera_zoom, extent * 0.9)
                if video_motion:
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
                        camera_direction = np.array([1.0, 0.0, 0.0])
                        camera_up = np.array([0.0, 0.0, 1.0])
                    elif amass_camera_mode == "follow-root":
                        root_rotation = (
                            transforms[0, 0, :3, :3].detach().cpu().numpy()
                        )
                        camera_direction = root_rotation @ np.array(
                            [0.0, 0.0, 1.0]
                        )
                        camera_up = root_rotation @ np.array([0.0, 1.0, 0.0])
                    else:
                        camera_direction = fixed_amass_direction
                        camera_up = fixed_amass_up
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

                smplx_image = render_front_view(
                    renderer,
                    smplx_vertices,
                    engine.model.faces,
                    gray,
                    camera_pose,
                    smooth=True,
                    shaded=True,
                )
                mesh_image = render_front_view(
                    renderer,
                    mesh_vertices,
                    faces,
                    mesh_display_colors,
                    camera_pose,
                    smooth=False,
                    shaded=False
                )

                stem = f"frame_{frame_index:06d}"
                cv2.imwrite(
                    str(output_dir / f"{stem}_smplx_front.png"),
                    cv2.cvtColor(smplx_image, cv2.COLOR_RGB2BGR),
                )
                cv2.imwrite(
                    str(output_dir / f"{stem}_mesh_front.png"),
                    cv2.cvtColor(mesh_image, cv2.COLOR_RGB2BGR),
                )

                if save_sheet:
                    resize_method = (
                    cv2.INTER_AREA
                    if image_width > tile_width or image_height > tile_height
                    else cv2.INTER_CUBIC
                    )
                    smplx_tile = cv2.resize(
                        smplx_image,
                        (tile_width, tile_height),
                        interpolation=resize_method,
                    )
                    mesh_tile = cv2.resize(
                        mesh_image,
                        (tile_width, tile_height),
                        interpolation=resize_method,
                    )
                    block = item_index // columns
                    column = item_index % columns
                    x = label_width + column * tile_width
                    y = block * block_height
                    sheet[y : y + tile_height, x : x + tile_width] = smplx_tile
                    sheet[
                        y + tile_height : y + 2 * tile_height,
                        x : x + tile_width,
                    ] = mesh_tile
                    cv2.putText(
                        sheet,
                        str(frame_index),
                        (x + 7, y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (30, 30, 30),
                        1,
                        cv2.LINE_AA,
                    )
                    if column == 0:
                        cv2.putText(
                            sheet, "SMPL-X", (10, y + tile_height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20),
                            2, cv2.LINE_AA,
                        )
                        cv2.putText(
                            sheet, "Mesh",
                            (25, y + tile_height + tile_height // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20),
                            2, cv2.LINE_AA,
                        )
                if item_index % 8 == 0 or item_index + 1 == len(frame_indices):
                    print(
                        f"-> camera-view progress: {item_index + 1}/"
                        f"{len(frame_indices)}"
                    )
    finally:
        renderer.delete()

    if save_sheet:
        sheet_path = output_dir / "smplx_mesh_front_comparison.png"
        cv2.imwrite(str(sheet_path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"-> saved video-camera comparison sheet: {sheet_path}")
        return sheet_path
    return output_dir


def run(args):
    mesh_directory = Path(args.mesh_directory).expanduser() if args.mesh_directory else None
    model_path = Path(args.model_path)
    motion_path = Path(args.amass_path or args.motion_video)
    motion_name = motion_path.stem

    if mesh_directory is not None:
        if not mesh_directory.is_dir():
            raise FileNotFoundError(f"Mesh directory does not exist: {mesh_directory}")
        input_id = args.input_id or mesh_directory.name
        driven_mesh = (
            Path(args.driven_mesh)
            if args.driven_mesh
            else find_sample_mesh(mesh_directory, input_id)
        )
        default_output_root = mesh_directory / "results" / motion_name
        cfg = SimpleNamespace(
            input_id=input_id,
            input_folder=mesh_directory,
            model_path=model_path,
            smplx_neutral_path=model_path / "smplx" / "SMPLX_NEUTRAL.npz",
            output_root=(
                Path(args.output_folder)
                if args.output_folder
                else Path(args.output_mesh_dir)
                if args.output_mesh_dir
                else default_output_root
            ),
        )
        # Simplified mode intentionally keeps every deliverable in one folder.
        cfg.mesh_dir = cfg.output_root
        cfg.video_dir = cfg.output_root
        smplx_dir = (
            Path(args.smplx_dir)
            if args.smplx_dir
            else mesh_directory.parent / "smplx" / input_id
        )
        weight_path = (
            Path(args.output_weights)
            if args.output_weights
            else cfg.output_root / f"double_rigged_data_{input_id}.npz"
        )
        video_path = (
            Path(args.output_video)
            if args.output_video
            else cfg.output_root / f"{motion_name}.mp4"
        )
        converted_obj_path = (
            Path(args.converted_obj)
            if args.converted_obj
            else cfg.output_root / f"{driven_mesh.stem}.obj"
        )
        motion_cache_root = mesh_directory / "results"
    else:
        driven_mesh = Path(args.driven_mesh) if args.driven_mesh else None
        input_id = args.input_id or (driven_mesh.stem if driven_mesh else None)
        if input_id is None:
            raise ValueError(
                "Specify a mesh directory, --input-id, or --driven-mesh"
            )
        cfg = SimpleNamespace(
            input_id=input_id,
            input_folder=Path(args.input_folder),
            model_path=model_path,
            smplx_neutral_path=model_path / "smplx" / "SMPLX_NEUTRAL.npz",
        )
        legacy_output_root = cfg.input_folder / "results" / input_id
        cfg.output_root = (
            Path(args.output_folder) if args.output_folder else legacy_output_root
        )
        if args.output_mesh_dir:
            cfg.mesh_dir = Path(args.output_mesh_dir)
            if not args.output_folder:
                cfg.output_root = cfg.mesh_dir.parent
        else:
            cfg.mesh_dir = cfg.output_root / "mesh"
        cfg.video_dir = cfg.output_root / "video"
        smplx_dir = Path(args.smplx_dir) if args.smplx_dir else None
        weight_path = (
            Path(args.output_weights)
            if args.output_weights
            else cfg.output_root / "weights" / f"double_rigged_data_{input_id}.npz"
        )
        video_path = (
            Path(args.output_video)
            if args.output_video
            else cfg.video_dir
            / f"double_{input_id}_{'amass' if args.amass_path else 'video_motion'}.mp4"
        )
        converted_obj_path = None
        motion_cache_root = cfg.output_root.parent

    for directory in (cfg.mesh_dir, cfg.video_dir, weight_path.parent):
        directory.mkdir(parents=True, exist_ok=True)
    video_path.parent.mkdir(parents=True, exist_ok=True)

    params_path = Path(args.params) if args.params else (
        smplx_dir / "optimized_params.pkl"
        if smplx_dir
        else cfg.input_folder / "smplx_v11" / input_id / "optimized_params.pkl"
    )
    source_path = Path(args.source_mesh) if args.source_mesh else (
        smplx_dir / "optimized_smplx.obj"
        if smplx_dir
        else cfg.input_folder / "smplx_v11" / input_id / "optimized_smplx.obj"
    )
    target_source_path = (
        driven_mesh or cfg.input_folder / "color_mesh" / f"{input_id}.obj"
    )
    if not target_source_path.is_file():
        raise FileNotFoundError(f"driven mesh does not exist: {target_source_path}")
    if converted_obj_path is None:
        converted_obj_path = (
            Path(args.converted_obj)
            if args.converted_obj
            else cfg.mesh_dir / "converted_input" / f"{target_source_path.stem}.obj"
        )
    target_path = prepare_driven_mesh(target_source_path, converted_obj_path)
    for label, path in (
        ("fitted SMPL-X mesh", source_path),
        ("fitted SMPL-X parameters", params_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")

    print("-> resolved input/output paths:")
    if mesh_directory is not None:
        print(f"   mesh folder : {mesh_directory}")
        print(f"   motion name : {motion_name}")
    print(f"   driven input: {target_source_path}")
    if target_path != target_source_path:
        print(f"   driven OBJ  : {target_path}")
    print(f"   SMPL-X mesh : {source_path}")
    print(f"   SMPL-X params: {params_path}")
    print(f"   mesh outputs: {cfg.mesh_dir}")
    print(f"   weights     : {weight_path}")
    print(f"   output video: {video_path}")

    engine = SMPLXEngine(cfg, device=args.device)
    motion_data = load_motion_source(
        device=engine.device,
        output_root=motion_cache_root,
        amass_path=args.amass_path,
        motion_video=args.motion_video,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        frame_stride=args.frame_stride,
        lhm_root=args.lhm_root,
        lhm_model_path=args.lhm_model_path,
        lhm_fitting_steps=args.lhm_fitting_steps,
        lhm_kp_mode=args.lhm_kp_mode,
        visualize_motion_fit=args.visualize_motion_fit,
    )
    with open(params_path, "rb") as handle:
        params = pickle.load(handle)
    source_v, source_f = igl.read_triangle_mesh(str(source_path))
    target_v, target_f, colors = MeshRepair.read_obj_with_vertex_colors(target_path)
    print(f"-> source: {source_path}")
    print(f"-> target: {target_path}, vertices={len(target_v)}, faces={len(target_f)}")

    result = bind_double_layer(
        source_v, source_f, engine.smplx_weights.detach().cpu().numpy(),
        target_v, target_f, args,
    )
    weights, matched, bridge_matched, pairs, pair_distance, donor = result
    debug_path = cfg.mesh_dir / "double_layer_pairs.ply"
    export_pair_debug(debug_path, target_v, pairs, donor)
    initial_match_debug_path = cfg.mesh_dir / "initial_matched_vertices.ply"
    export_initial_match_debug(initial_match_debug_path, target_v, matched)
    np.savez_compressed(
        weight_path,
        V=target_v, f=target_f, weights=weights, matched=matched,
        bridge_matched=bridge_matched, bridge_pairs=pairs,
        bridge_distances=pair_distance, bridge_donors=donor,
    )

    full_pose, betas, scale, transl = engine.get_full_pose(params)
    current_a, _ = engine.compute_lbs_matrices(full_pose, betas)
    v_observed = engine.to_tensor(target_v)
    w_observed = engine.to_tensor(weights)
    v_centered = v_observed / (scale + 1e-8) - transl
    xpose_path = cfg.mesh_dir / "double_xpose.obj"
    trimesh.Trimesh(
        v_centered.detach().cpu().numpy(), target_f,
        vertex_colors=colors, process=False,
    ).export(xpose_path)
    v_tpose = engine.apply_lbs(v_centered, w_observed, current_a, inverse=True)
    tpose_path = cfg.mesh_dir / "double_tpose.obj"
    trimesh.Trimesh(
        v_tpose.detach().cpu().numpy(), target_f,
        vertex_colors=colors, process=False,
    ).export(tpose_path)

    animate_and_render(
        engine=engine,
        v_tpose=v_tpose,
        weights=w_observed,
        faces=target_f,
        vertex_colors=colors,
        betas=betas,
        output_root=motion_cache_root,
        video_path=video_path,
        amass_path=args.amass_path,
        motion_video=args.motion_video,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        frame_stride=args.frame_stride,
        output_fps=args.output_fps,
        width=args.render_width,
        height=args.render_height,
        camera_distance=args.camera_distance,
        camera_zoom=args.camera_zoom,
        lhm_root=args.lhm_root,
        lhm_model_path=args.lhm_model_path,
        lhm_fitting_steps=args.lhm_fitting_steps,
        lhm_kp_mode=args.lhm_kp_mode,
        visualize_motion_fit=args.visualize_motion_fit,
        motion_data=motion_data,
        driven_mesh_dir=(
            Path(args.driven_mesh_output_dir)
            if args.driven_mesh_output_dir
            else cfg.output_root
            if mesh_directory is not None
            else cfg.mesh_dir / "driven_frames"
        ) if args.save_driven_meshes else None,
        driven_mesh_interval=args.driven_mesh_interval,
        amass_camera_mode=args.amass_camera_mode,
    )
    comparison_path = None
    if args.save_driven_meshes or args.render_frame_comparison:
        comparison_output_dir = (
            Path(args.driven_mesh_output_dir)
            if args.driven_mesh_output_dir
            else cfg.output_root
            if mesh_directory is not None
            else cfg.mesh_dir / "driven_frames"
        )
        comparison_path = render_frame_front_comparisons(
            engine=engine,
            v_tpose=v_tpose,
            weights=w_observed,
            faces=target_f,
            vertex_colors=colors,
            betas=betas,
            motion_data=motion_data,
            output_dir=comparison_output_dir,
            interval=args.driven_mesh_interval,
            camera_distance=args.camera_distance,
            camera_zoom=args.camera_zoom,
            video_motion=bool(args.motion_video),
            amass_camera_mode=args.amass_camera_mode,
            image_width=args.comparison_image_size or args.render_width,
            image_height=args.comparison_image_size or args.render_height,
            tile_size=args.comparison_tile_size,
            columns=args.comparison_columns,
        )
    print(f"-> bridge debug saved to {debug_path} (green=donor, red=recipient)")
    print(
        f"-> initial match debug saved to {initial_match_debug_path} "
        "(red=matched, gray=unmatched)"
    )
    print(f"-> saved {xpose_path}")
    print(f"-> saved {tpose_path}")
    print(f"-> saved {video_path}")
    if comparison_path is not None:
        print(f"-> saved {comparison_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Drive a double-layer mesh. Simplified usage: animate_double.py "
            "<mesh_directory> <AMASS.npz-or-video>."
        )
    )
    parser.add_argument(
        "mesh_directory",
        nargs="?",
        help=(
            "Character mesh directory, for example outputs/person. "
            "Automatically reads <ID>_sample.glb and ../smplx/<ID>/, then writes "
            "to results/<motion-name>/."
        ),
    )
    parser.add_argument(
        "motion_source",
        nargs="?",
        help="Motion file: .npz for AMASS or a common video format for video motion.",
    )
    parser.add_argument(
        "--driven-mesh", "--target-mesh", dest="driven_mesh",
        help="Colored double-layer character mesh to animate (OBJ or GLB); GLB is converted to OBJ first.",
    )
    parser.add_argument(
        "--converted-obj",
        help=(
            "Path for the converted OBJ; defaults to "
            "<output-mesh-dir>/converted_input/<GLB-filename>.obj."
        ),
    )
    parser.add_argument(
        "--smplx-dir",
        help=(
            "Directory containing the fitted SMPL-X result; reads optimized_smplx.obj "
            "and optimized_params.pkl by default."
        ),
    )
    parser.add_argument(
        "--output-video", "--video-path", dest="output_video",
        help="Full output MP4 path.",
    )
    parser.add_argument(
        "--output-mesh-dir",
        help="Directory for double_tpose.obj, double_xpose.obj, and diagnostic point clouds.",
    )
    parser.add_argument(
        "--save-driven-meshes",
        action="store_true",
        help=(
            "Save the animated mesh sequence and render matching SMPL-X/mesh images "
            "from the video camera plus contact sheets; defaults to every 100 frames."
        ),
    )
    parser.add_argument(
        "--render-frame-comparison",
        action="store_true",
        help=(
            "Render interval-frame SMPL-X/mesh images and contact sheets using the main "
            "video camera without saving OBJ files. --save-driven-meshes includes this."
        ),
    )
    parser.add_argument(
        "--driven-mesh-interval",
        type=int,
        default=100,
        help="Frame interval for driven OBJs and camera-matched comparisons (default: 100).",
    )
    parser.add_argument(
        "--driven-mesh-output-dir",
        help="Driven-mesh output directory; defaults to <output-mesh-dir>/driven_frames.",
    )
    parser.add_argument(
        "--comparison-image-size",
        type=int,
        default=1600,
        help=(
            "Square resolution of individual SMPL-X/mesh PNGs (default: 1600). "
            "This does not change contact-sheet thumbnail size."
        ),
    )
    parser.add_argument(
        "--comparison-tile-size",
        type=int,
        default=256,
        help=(
            "Contact-sheet thumbnail width (default: 256); does not affect individual "
            "high-resolution PNGs controlled by --comparison-image-size."
        ),
    )
    parser.add_argument(
        "--comparison-columns",
        type=int,
        default=8,
        help="Maximum frames per contact-sheet group (default: 8).",
    )
    parser.add_argument(
        "--output-weights",
        help="Full output path for the skinning-weight NPZ.",
    )
    parser.add_argument(
        "--input-id",
        default=None,
        help="ID used by the legacy directory layout; defaults to the driven mesh filename.",
    )
    parser.add_argument("--input-folder", default=".")
    parser.add_argument(
        "--model-path",
        default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/models"),
        help="SMPL-X models root directory.",
    )
    parser.add_argument("--output-folder", help="Legacy structured output root.")
    parser.add_argument(
        "--source-mesh",
        help="Advanced override: specify optimized_smplx.obj directly.",
    )
    parser.add_argument(
        "--params",
        help="Advanced override: specify optimized_params.pkl directly.",
    )
    parser.add_argument("--device", default="cuda")
    motion_group = parser.add_mutually_exclusive_group()
    motion_group.add_argument("--amass-path", help="AMASS stageii.npz motion file.")
    motion_group.add_argument(
        "--motion-video",
        help="Arbitrary target-motion video fitted to SMPL-X by LHM.",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--output-fps", type=float)
    parser.add_argument("--render-width", type=int, default=800)
    parser.add_argument("--render-height", type=int, default=800)
    parser.add_argument("--camera-distance", type=float, default=3.5)
    parser.add_argument(
        "--camera-zoom",
        type=float,
        default=1.7,
        help=(
            "Camera zoom shared by videos and still images (default: 1.7). "
            "A value of 1.0 reproduces the legacy framing; larger values enlarge the subject."
        ),
    )
    parser.add_argument(
        "--amass-camera-mode",
        choices=("first-frame-front", "fixed-x", "follow-root"),
        default="first-frame-front",
        help=(
            "AMASS video camera mode: the default locks to the first-frame front; "
            "fixed-x uses the legacy +X camera; follow-root tracks the character front."
        ),
    )
    parser.add_argument("--lhm-root", default=None)
    parser.add_argument("--lhm-model-path")
    parser.add_argument(
        "--lhm-fitting-steps",
        type=int,
        nargs=2,
        metavar=("STAGE1", "STAGE2"),
        default=[30, 50],
    )
    parser.add_argument("--lhm-kp-mode", default="vitpose")
    parser.add_argument("--visualize-motion-fit", action="store_true")
    parser.add_argument("--match-distance", type=float, default=0.05,
                        help="Reliable SMPL-X match distance as bbox-diagonal fraction.")
    parser.add_argument("--normal-angle-threshold", type=float, default=35.0)
    parser.add_argument("--layer-min-distance", type=float, default=0.00005,
                        help="Minimum bridge length as bbox-diagonal fraction.")
    parser.add_argument("--layer-max-distance", type=float, default=0.015,
                        help="Maximum bridge length as bbox-diagonal fraction.")
    parser.add_argument("--layer-k", type=int, default=24)
    parser.add_argument("--layer-normal-angle", type=float, default=30.0,
                        help="Maximum unsigned normal-axis difference in degrees.")
    parser.add_argument("--layer-normal-alignment", type=float, default=0.8,
                        help="Minimum abs(dot(bridge direction, endpoint normal)).")
    parser.add_argument("--bridge-weight", type=float, default=20.0)
    parser.add_argument("--bridge-iterations", type=int, default=30)
    parser.add_argument("--bridge-alpha", type=float, default=0.8)
    args = parser.parse_args()
    if args.motion_source:
        if args.amass_path or args.motion_video:
            parser.error(
                "Do not combine positional motion_source with --amass-path "
                "or --motion-video"
            )
        motion_source = Path(args.motion_source)
        if motion_source.suffix.lower() == ".npz":
            args.amass_path = args.motion_source
        elif motion_source.suffix.lower() in (
            ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
        ):
            args.motion_video = args.motion_source
        else:
            parser.error(
                "Cannot infer motion type: use an AMASS .npz or a common "
                "video extension"
            )
    if bool(args.amass_path) == bool(args.motion_video):
        parser.error(
            "Specify exactly one positional motion file, --amass-path, "
            "or --motion-video"
        )
    if not 0.0 <= args.bridge_alpha <= 1.0:
        parser.error("--bridge-alpha must be in [0, 1]")
    if not 0.0 <= args.layer_normal_alignment <= 1.0:
        parser.error("--layer-normal-alignment must be in [0, 1]")
    if args.layer_min_distance >= args.layer_max_distance:
        parser.error("--layer-min-distance must be smaller than --layer-max-distance")
    if args.driven_mesh_interval < 1:
        parser.error("--driven-mesh-interval must be at least 1")
    if args.comparison_tile_size < 64:
        parser.error("--comparison-tile-size must be at least 64")
    if args.comparison_image_size is not None and args.comparison_image_size < 64:
        parser.error("--comparison-image-size must be at least 64")
    if args.camera_zoom <= 0:
        parser.error("--camera-zoom must be positive")
    if args.comparison_columns < 1:
        parser.error("--comparison-columns must be at least 1")
    return args


if __name__ == "__main__":
    run(parse_args())
