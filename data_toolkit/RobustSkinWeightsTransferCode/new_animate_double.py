"""Double-layer animation with T-pose cleanup and Poisson reconstruction.

This keeps animate_double's binding and motion pipeline, but repairs the mesh
after it has been inverse-skinned to T-pose. Stretched/long triangles are
removed, Screened Poisson fills the resulting holes, and colors plus skinning
weights are transferred to the reconstructed vertices before animation.
"""

import argparse
import multiprocessing as mp
import pickle
import tempfile
from pathlib import Path
from types import SimpleNamespace

import igl
import numpy as np
import pymeshlab as ml
import trimesh

from animate import MeshRepair, SMPLXEngine
from animate_double import (
    animate_and_render,
    bind_double_layer,
    export_initial_match_debug,
    export_pair_debug,
    find_sample_mesh,
    normalize_rows,
    prepare_driven_mesh,
    render_frame_front_comparisons,
)
from animate_uv import load_motion_source
from src.utils import find_closest_point_on_surface, interpolate_attribute_from_bary


def remove_stretched_long_edge_faces(
    reference_vertices,
    tpose_vertices,
    faces,
    skinning_weights=None,
    stretch_threshold=3.0,
    long_edge_factor=8.0,
    cleanup_rings=2,
    contact_only=True,
    contact_weight_threshold=0.15,
):
    """Remove triangles with abnormally stretched or absolutely long edges.

    ``reference_vertices`` is the centered observed-pose mesh before inverse
    skinning. Comparing corresponding edge lengths separates inverse-LBS
    stretching from naturally large triangles already present in the input.
    """
    reference_vertices = np.asarray(reference_vertices, dtype=np.float64)
    tpose_vertices = np.asarray(tpose_vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if reference_vertices.shape != tpose_vertices.shape:
        raise ValueError(
            "Reference and T-pose vertex arrays must have the same shape: "
            f"{reference_vertices.shape} != {tpose_vertices.shape}"
        )
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"Expected non-empty triangular faces, got {faces.shape}")

    reference_lengths = np.asarray(
        igl.edge_lengths(reference_vertices, faces), dtype=np.float64
    )
    tpose_lengths = np.asarray(
        igl.edge_lengths(tpose_vertices, faces), dtype=np.float64
    )
    finite_edges = np.isfinite(tpose_lengths) & (tpose_lengths > 1e-12)
    if not np.any(finite_edges):
        raise RuntimeError("T-pose has no finite, non-zero mesh edges")

    typical_edge_length = float(np.median(tpose_lengths[finite_edges]))
    stretch_ratio = tpose_lengths / np.maximum(reference_lengths, 1e-12)
    invalid_faces = ~np.all(np.isfinite(tpose_lengths), axis=1)
    if stretch_threshold > 0:
        invalid_faces |= np.any(stretch_ratio > stretch_threshold, axis=1)

    absolute_limit = float("inf")
    if long_edge_factor > 0:
        absolute_limit = typical_edge_length * long_edge_factor
        invalid_faces |= np.any(tpose_lengths > absolute_limit, axis=1)

    contact_candidate = np.ones(len(faces), dtype=bool)
    if contact_only:
        if skinning_weights is None:
            raise ValueError("contact-only cleanup requires skinning weights")
        skinning_weights = np.asarray(skinning_weights, dtype=np.float64)
        if skinning_weights.shape[0] != len(tpose_vertices):
            raise ValueError("Skinning weights and T-pose vertices do not match")
        if skinning_weights.shape[1] < 22:
            raise ValueError("Expected at least 22 SMPL-X joint weights")

        # SMPL-X body joint layout: torso/core, left arm chain, right arm
        # chain. MANO finger joints, when present, are included with their arm.
        torso_joints = [0, 1, 2, 3, 6, 9, 12, 15]
        left_arm_joints = [13, 16, 18, 20]
        right_arm_joints = [14, 17, 19, 21]
        if skinning_weights.shape[1] >= 55:
            left_arm_joints.extend(range(25, 40))
            right_arm_joints.extend(range(40, 55))
        torso_score = skinning_weights[:, torso_joints].sum(axis=1)
        left_score = skinning_weights[:, left_arm_joints].sum(axis=1)
        right_score = skinning_weights[:, right_arm_joints].sum(axis=1)
        region = np.argmax(
            np.stack((torso_score, left_score, right_score), axis=1), axis=1
        )
        face_regions = region[faces]
        crosses_torso_left = (
            np.any(face_regions == 0, axis=1)
            & np.any(face_regions == 1, axis=1)
        )
        crosses_torso_right = (
            np.any(face_regions == 0, axis=1)
            & np.any(face_regions == 2, axis=1)
        )
        mixed_left = (
            (torso_score >= contact_weight_threshold)
            & (left_score >= contact_weight_threshold)
        )
        mixed_right = (
            (torso_score >= contact_weight_threshold)
            & (right_score >= contact_weight_threshold)
        )
        contact_candidate = (
            crosses_torso_left
            | crosses_torso_right
            | np.any((mixed_left | mixed_right)[faces], axis=1)
        )
        invalid_faces &= contact_candidate

    directly_invalid_faces = invalid_faces.copy()
    # A self-contact bridge is usually wider than the semantically mixed seed
    # faces. Once a torso/arm seed is found, grow over *all* adjacent faces:
    # edge fragments often already carry a pure arm or pure torso weight and
    # would otherwise escape the semantic mask. The semantic test still
    # controls where cleanup starts, so elbows and other unrelated regions do
    # not become independent deletion seeds.
    for _ in range(int(cleanup_rings)):
        touched_vertices = np.zeros(len(tpose_vertices), dtype=bool)
        touched_vertices[faces[invalid_faces].reshape(-1)] = True
        invalid_faces |= np.any(touched_vertices[faces], axis=1)

    kept_faces = faces[~invalid_faces]
    if len(kept_faces) == 0:
        raise RuntimeError(
            "T-pose cleanup removed every face; increase --stretch-threshold "
            "or --long-edge-factor"
        )
    kept_vertex_ids, remapped_faces = np.unique(
        kept_faces.reshape(-1), return_inverse=True
    )
    cleaned_vertices = tpose_vertices[kept_vertex_ids]
    cleaned_faces = remapped_faces.reshape(-1, 3).astype(np.int64)
    finite_ratios = stretch_ratio[np.isfinite(stretch_ratio)]
    stats = {
        "input_vertices": int(len(tpose_vertices)),
        "input_faces": int(len(faces)),
        "cleaned_vertices": int(len(cleaned_vertices)),
        "cleaned_faces": int(len(cleaned_faces)),
        "removed_faces": int(invalid_faces.sum()),
        "directly_invalid_faces": int(directly_invalid_faces.sum()),
        "cleanup_rings": int(cleanup_rings),
        "contact_only": bool(contact_only),
        "contact_candidate_faces": int(contact_candidate.sum()),
        "contact_weight_threshold": float(contact_weight_threshold),
        "typical_edge_length": typical_edge_length,
        "absolute_edge_limit": absolute_limit,
        "maximum_stretch_ratio": (
            float(finite_ratios.max()) if len(finite_ratios) else float("nan")
        ),
    }
    print(
        "-> T-pose long-edge cleanup: "
        f"removed {stats['removed_faces']} / {stats['input_faces']} faces "
        f"({stats['directly_invalid_faces']} direct + "
        f"{stats['cleanup_rings']} neighbor rings); "
        f"kept {stats['cleaned_vertices']} vertices and "
        f"{stats['cleaned_faces']} faces"
    )
    print(
        f"   median edge={typical_edge_length:.8f}, "
        f"absolute limit={absolute_limit:.8f}, "
        f"maximum stretch={stats['maximum_stretch_ratio']:.4f}x"
    )
    if contact_only:
        print(
            "   semantic contact mask: "
            f"{stats['contact_candidate_faces']} torso/arm candidate faces, "
            f"weight threshold={contact_weight_threshold:g}"
        )
    return cleaned_vertices, cleaned_faces, kept_vertex_ids, invalid_faces, stats


def _poisson_worker(
    points,
    point_normals,
    depth,
    scale,
    samples_per_node,
    point_weight,
    iterations,
    output_path,
):
    """Run the crash-prone C++ plugin outside the main animation process."""
    mesh_set = ml.MeshSet()
    mesh_set.add_mesh(
        ml.Mesh(vertex_matrix=points, v_normals_matrix=point_normals),
        "cleaned_tpose_oriented_points",
    )
    mesh_set.generate_surface_reconstruction_screened_poisson(
        depth=int(depth),
        scale=float(scale),
        samplespernode=float(samples_per_node),
        pointweight=float(point_weight),
        iters=int(iterations),
        preclean=True,
    )
    reconstructed = mesh_set.current_mesh()
    np.savez_compressed(
        output_path,
        vertices=np.asarray(reconstructed.vertex_matrix(), dtype=np.float64),
        faces=np.asarray(reconstructed.face_matrix(), dtype=np.int64),
    )


def _run_poisson_subprocess(
    points,
    point_normals,
    depth,
    scale,
    samples_per_node,
    point_weight,
    iterations,
):
    """Return None when MeshLab aborts/segfaults so a safer retry is possible."""
    with tempfile.TemporaryDirectory(prefix="new_animate_poisson_") as tmp:
        output_path = str(Path(tmp) / "poisson_result.npz")
        process = mp.get_context("spawn").Process(
            target=_poisson_worker,
            args=(
                points,
                point_normals,
                depth,
                scale,
                samples_per_node,
                point_weight,
                iterations,
                output_path,
            ),
        )
        process.start()
        process.join()
        if process.exitcode != 0 or not Path(output_path).is_file():
            print(
                "[Warning] Screened Poisson worker failed "
                f"(exit code {process.exitcode}, depth={depth}, "
                f"samples={len(points)}); retrying with safer settings",
                flush=True,
            )
            return None
        with np.load(output_path) as result:
            return result["vertices"].copy(), result["faces"].copy()


def screened_poisson_reconstruct(
    vertices,
    faces,
    depth=10,
    scale=1.1,
    max_points=300000,
    samples_per_node=1.5,
    point_weight=4.0,
    iterations=8,
):
    """Reconstruct from a sanitized oriented point cloud.

    Passing the open/non-manifold outer-layer face topology directly to some
    PyMeshLab builds can crash inside the C++ Poisson plugin. Poisson only
    needs oriented samples, so compute robust vertex normals first and discard
    the problematic input faces at the plugin boundary.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    normals = np.asarray(
        igl.per_vertex_normals(vertices, faces), dtype=np.float64
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = (
        np.all(np.isfinite(vertices), axis=1)
        & np.all(np.isfinite(normals), axis=1)
        & np.isfinite(lengths)
        & (lengths > 1e-12)
    )
    points = vertices[valid]
    point_normals = normals[valid] / lengths[valid, None]
    if len(points) < 3:
        raise RuntimeError("Too few valid oriented samples for Screened Poisson")
    if max_points > 0 and len(points) > max_points:
        # Deterministic even sampling avoids per-run geometry changes while
        # bounding Poisson memory and octree construction time.
        sample_ids = np.linspace(
            0, len(points) - 1, num=int(max_points), dtype=np.int64
        )
        points = points[sample_ids]
        point_normals = point_normals[sample_ids]
    print(
        "-> starting Screened Poisson from oriented points: "
        f"samples={len(points)}, depth={depth}, scale={scale:g}, "
        f"samples/node={samples_per_node:g}, point weight={point_weight:g}, "
        f"iterations={iterations}",
        flush=True,
    )
    # A segfault in a MeshLab plugin cannot be caught by Python. Isolating it
    # in a spawned process lets us retry instead of losing binding/cleanup work.
    attempts = [
        (int(depth), len(points)),
        (max(8, int(depth) - 1), min(len(points), 180000)),
        (max(8, int(depth) - 2), min(len(points), 100000)),
    ]
    result = None
    used_depth = int(depth)
    used_count = len(points)
    for attempt_depth, attempt_count in dict.fromkeys(attempts):
        attempt_points = points
        attempt_normals = point_normals
        if attempt_count < len(points):
            ids = np.linspace(
                0, len(points) - 1, num=attempt_count, dtype=np.int64
            )
            attempt_points = points[ids]
            attempt_normals = point_normals[ids]
        print(
            "-> Poisson worker attempt: "
            f"samples={len(attempt_points)}, depth={attempt_depth}",
            flush=True,
        )
        result = _run_poisson_subprocess(
            attempt_points,
            attempt_normals,
            attempt_depth,
            scale,
            samples_per_node,
            point_weight,
            iterations,
        )
        if result is not None:
            used_depth = attempt_depth
            used_count = len(attempt_points)
            break
    if result is None:
        raise RuntimeError(
            "Screened Poisson failed in all isolated attempts; try "
            "--poisson-depth 8 --poisson-max-points 80000"
        )
    output_vertices, output_faces = result
    if len(output_vertices) == 0 or len(output_faces) == 0:
        raise RuntimeError("Screened Poisson produced an empty mesh")
    if not np.all(np.isfinite(output_vertices)):
        raise RuntimeError("Screened Poisson produced non-finite vertices")
    print(
        "-> Screened Poisson reconstruction: "
        f"vertices={len(output_vertices)}, faces={len(output_faces)}, "
        f"depth={used_depth}, samples={used_count}"
    )
    return output_vertices, output_faces


def narrow_band_reconstruct(
    vertices,
    faces,
    resolution=512,
    band=1.0,
    project_back=0.0,
    device="cuda",
):
    """Rebuild a TRELLIS-style narrow-band shell after contact cutting."""
    import cumesh
    import torch

    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Cannot narrow-band remesh an empty surface")
    torch_device = torch.device(device)
    if torch_device.type != "cuda":
        raise ValueError("TRELLIS narrow-band remeshing requires CUDA")

    vertices_t = torch.as_tensor(vertices, device=torch_device)
    faces_t = torch.as_tensor(faces, device=torch_device)
    aabb_min = vertices_t.amin(dim=0)
    aabb_max = vertices_t.amax(dim=0)
    center = (aabb_min + aabb_max) * 0.5
    scale = float((aabb_max - aabb_min).amax().item())
    if not np.isfinite(scale) or scale <= 1e-8:
        raise RuntimeError("Cleaned T-pose has an invalid bounding box")

    bvh = cumesh.cuBVH(vertices_t, faces_t)
    remesh_scale = (
        (float(resolution) + 3.0 * float(band)) / float(resolution) * scale
    )
    print(
        "-> TRELLIS narrow-band reconstruction: "
        f"resolution={resolution}, band={band:g}, "
        f"project_back={project_back:g}, scale={remesh_scale:.8f}"
    )
    output_vertices_t, output_faces_t = cumesh.remeshing.remesh_narrow_band_dc(
        vertices_t,
        faces_t,
        center=center,
        scale=remesh_scale,
        resolution=int(resolution),
        band=float(band),
        project_back=float(project_back),
        verbose=True,
        bvh=bvh,
    )
    output_vertices = output_vertices_t.detach().cpu().numpy().astype(
        np.float64, copy=False
    )
    output_faces = output_faces_t.detach().cpu().numpy().astype(
        np.int64, copy=False
    )
    if len(output_vertices) == 0 or len(output_faces) == 0:
        raise RuntimeError("Narrow-band reconstruction produced an empty mesh")
    if not np.all(np.isfinite(output_vertices)):
        raise RuntimeError("Narrow-band reconstruction produced invalid vertices")
    print(
        "-> narrow-band shell reconstructed: "
        f"vertices={len(output_vertices)}, faces={len(output_faces)}"
    )
    return output_vertices, output_faces


def close_cut_boundaries(
    vertices,
    faces,
    max_hole_size=10000,
    hole_edge_factor=1.5,
    remesh_iterations=10,
):
    """Close each cut boundary without globally re-wrapping the human mesh.

    Unlike Screened Poisson, MeshLab's hole closer only triangulates existing
    boundary loops.  It therefore cannot bridge two disconnected surfaces
    merely because they are spatially close, which is important after cutting
    an arm/torso self-contact sheet.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    mesh_set = ml.MeshSet()
    mesh_set.add_mesh(
        ml.Mesh(vertex_matrix=vertices, face_matrix=faces),
        "cut_tpose",
    )
    # Generated meshes and the newly cut contact area can contain edges shared
    # by more than two faces. `meshing_close_holes` refuses such input, so make
    # the cut surface edge-manifold first. This is local topology cleanup: it
    # does not run a global remesher or reconnect nearby arm/torso surfaces.
    faces_before_manifold = mesh_set.current_mesh().face_number()
    mesh_set.meshing_repair_non_manifold_edges(method="Remove Faces")
    mesh_set.meshing_repair_non_manifold_vertices(vertdispratio=0.0)
    mesh_set.meshing_remove_unreferenced_vertices()
    faces_after_manifold = mesh_set.current_mesh().face_number()
    removed_non_manifold_faces = (
        faces_before_manifold - faces_after_manifold
    )
    if removed_non_manifold_faces:
        print(
            "-> edge-manifold cleanup before hole filling: removed "
            f"{removed_non_manifold_faces} faces"
        )

    manifold_mesh = mesh_set.current_mesh()
    manifold_vertices = np.asarray(manifold_mesh.vertex_matrix(), dtype=np.float64)
    manifold_faces = np.asarray(manifold_mesh.face_matrix(), dtype=np.int64)
    edge_lengths = np.asarray(
        igl.edge_lengths(manifold_vertices, manifold_faces), dtype=np.float64
    )
    finite_edges = edge_lengths[
        np.isfinite(edge_lengths) & (edge_lengths > 1e-12)
    ]
    bbox_diagonal = float(np.linalg.norm(np.ptp(manifold_vertices, axis=0)))
    if len(finite_edges) == 0 or bbox_diagonal <= 1e-12:
        raise RuntimeError("Cannot determine a target edge length for hole filling")
    target_edge_length = float(np.median(finite_edges) * hole_edge_factor)
    target_edge_percent = max(target_edge_length / bbox_diagonal * 100.0, 1e-6)

    try:
        mesh_set.meshing_close_holes(
            maxholesize=int(max_hole_size),
            selected=False,
            # Keep the cap faces selected so that they can be remeshed without
            # changing any of the original, already-good surface (hands in
            # particular are very sensitive to global remeshing).
            newfaceselected=True,
            selfintersection=True,
            # MeshLab's built-in refined hole filling can still leave fan-like
            # triangles spanning a strongly non-planar boundary.  Fill first,
            # then run explicit isotropic remeshing on the selected cap only.
            refinehole=False,
        )
        selected_cap_faces = mesh_set.current_mesh().selected_face_number()
        if selected_cap_faces and int(remesh_iterations) > 0:
            mesh_set.meshing_isotropic_explicit_remeshing(
                iterations=int(remesh_iterations),
                adaptive=False,
                selectedonly=True,
                targetlen=ml.PercentageValue(target_edge_percent),
                featuredeg=30.0,
                checksurfdist=False,
                splitflag=True,
                collapseflag=True,
                swapflag=True,
                smoothflag=True,
                # Reprojection onto the initial fan would preserve its flat,
                # stretched shape instead of allowing a smooth local patch.
                reprojectflag=False,
            )
            print(
                "-> isotropically remeshed local fill: "
                f"initial cap faces={selected_cap_faces}, "
                f"selected faces={mesh_set.current_mesh().selected_face_number()}, "
                f"iterations={int(remesh_iterations)}"
            )
    except ml.PyMeshLabException as exc:
        # Keeping a small open boundary is preferable to aborting after the
        # expensive binding stage or globally re-fusing the self-contact area.
        print(
            "[Warning] local boundary filling still failed after manifold "
            f"cleanup; keeping repaired boundaries open: {exc}"
        )
    repaired = mesh_set.current_mesh()
    output_vertices = np.asarray(repaired.vertex_matrix(), dtype=np.float64).copy()
    output_faces = np.asarray(repaired.face_matrix(), dtype=np.int64).copy()
    if len(output_vertices) == 0 or len(output_faces) == 0:
        raise RuntimeError("Local boundary filling produced an empty mesh")
    print(
        "-> local boundary filling: "
        f"vertices={len(output_vertices)}, faces={len(output_faces)}, "
        f"max hole size={max_hole_size}, target edge={target_edge_length:.8f} "
        f"({target_edge_percent:.6f}% bbox), "
        f"remesh iterations={int(remesh_iterations)}"
    )
    return output_vertices, output_faces


def transfer_reconstructed_attributes(
    source_vertices,
    source_faces,
    source_weights,
    source_colors,
    target_vertices,
):
    """Barycentrically transfer weights and colors from the cleaned surface."""
    _, face_ids, _, barycentric = find_closest_point_on_surface(
        target_vertices, source_vertices, source_faces
    )
    weights = interpolate_attribute_from_bary(
        np.asarray(source_weights), barycentric, face_ids, source_faces
    )
    weights = normalize_rows(weights).astype(np.float32)
    colors = interpolate_attribute_from_bary(
        np.asarray(source_colors, dtype=np.float64),
        barycentric,
        face_ids,
        source_faces,
    )
    colors = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    return weights, colors


def preserve_original_hands_after_poisson(
    source_vertices,
    source_faces,
    source_weights,
    source_colors,
    poisson_vertices,
    poisson_faces,
    poisson_weights,
    poisson_colors,
    source_threshold=0.02,
    poisson_threshold=0.10,
):
    """Replace Poisson hands with the untouched source hand surface.

    Screened Poisson can close the narrow gaps between fingers regardless of
    octree depth.  The source hand is already valid after contact cleanup, so
    retain it verbatim and use Poisson only outside the hand/wrist region.  A
    small semantic overlap band hides the two topological seams during
    rendering and skinning without globally remeshing the protected surface.
    """
    source_weights = np.asarray(source_weights)
    poisson_weights = np.asarray(poisson_weights)
    joint_count = min(source_weights.shape[1], poisson_weights.shape[1])
    if joint_count < 22:
        raise ValueError(
            "Hand preservation requires at least the 22 SMPL-X body joints"
        )

    left_joints = [20]
    right_joints = [21]
    if joint_count >= 55:
        left_joints.extend(range(25, 40))
        right_joints.extend(range(40, 55))

    def hand_score(weights):
        return np.maximum(
            weights[:, left_joints].sum(axis=1),
            weights[:, right_joints].sum(axis=1),
        )

    source_score = hand_score(source_weights)
    poisson_score = hand_score(poisson_weights)
    source_faces = np.asarray(source_faces, dtype=np.int64)
    poisson_faces = np.asarray(poisson_faces, dtype=np.int64)

    # Keep every source face touching the broad, low-threshold protected hand
    # region. Remove every Poisson face touching the narrower core hand region.
    # source_threshold < poisson_threshold deliberately creates a short
    # overlapping wrist band instead of a visible crack between two unrelated
    # boundary loops.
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

    source_patch_faces = source_faces[source_hand_faces]
    kept_poisson_faces = poisson_faces[~poisson_hand_faces]
    source_offset = len(poisson_vertices)
    combined_vertices = np.concatenate(
        (np.asarray(poisson_vertices), np.asarray(source_vertices)), axis=0
    )
    combined_faces = np.concatenate(
        (kept_poisson_faces, source_patch_faces + source_offset), axis=0
    )
    combined_weights = np.concatenate(
        (poisson_weights, source_weights), axis=0
    )
    combined_colors = np.concatenate(
        (np.asarray(poisson_colors), np.asarray(source_colors)), axis=0
    )

    used_vertices, remapped = np.unique(
        combined_faces.reshape(-1), return_inverse=True
    )
    combined_vertices = combined_vertices[used_vertices]
    combined_faces = remapped.reshape(-1, 3).astype(np.int64)
    combined_weights = combined_weights[used_vertices]
    combined_colors = combined_colors[used_vertices]
    print(
        "-> preserved original hands after Poisson: "
        f"removed_poisson_faces={int(poisson_hand_faces.sum())}, "
        f"added_source_faces={int(source_hand_faces.sum())}, "
        f"source_threshold={source_threshold:g}, "
        f"poisson_threshold={poisson_threshold:g}"
    )
    return (
        combined_vertices,
        combined_faces,
        combined_weights,
        combined_colors,
    )


def extract_outer_layer_for_poisson(
    vertices,
    faces,
    smplx_vertices,
    smplx_faces,
    normal_alignment_threshold=-0.1,
):
    """Keep the outward side of a TRELLIS narrow-band shell.

    Narrow-band remeshing creates two nearby sides. Screened Poisson fed both
    sides faithfully reconstructs internal cavities. We classify each target
    face against the outward normal of the closest SMPL-X surface location and
    retain the aligned side before Poisson completion.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    smplx_vertices = np.asarray(smplx_vertices, dtype=np.float64)
    smplx_faces = np.asarray(smplx_faces, dtype=np.int64)

    triangles = vertices[faces]
    face_centers = triangles.mean(axis=1)
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    face_normal_length = np.linalg.norm(face_normals, axis=1, keepdims=True)
    valid_face_normals = face_normal_length[:, 0] > 1e-12
    face_normals[valid_face_normals] /= face_normal_length[valid_face_normals]

    smplx_normals = np.asarray(
        igl.per_vertex_normals(smplx_vertices, smplx_faces), dtype=np.float64
    )
    _, closest_face_ids, _, barycentric = find_closest_point_on_surface(
        face_centers, smplx_vertices, smplx_faces
    )
    reference_normals = interpolate_attribute_from_bary(
        smplx_normals,
        barycentric,
        closest_face_ids,
        smplx_faces,
    )
    reference_length = np.linalg.norm(reference_normals, axis=1, keepdims=True)
    valid_reference = reference_length[:, 0] > 1e-12
    reference_normals[valid_reference] /= reference_length[valid_reference]
    alignment = np.einsum("ij,ij->i", face_normals, reference_normals)
    keep_faces = (
        valid_face_normals
        & valid_reference
        & np.isfinite(alignment)
        & (alignment >= normal_alignment_threshold)
    )
    if not np.any(keep_faces):
        raise RuntimeError(
            "Outer-layer classification rejected every face; lower "
            "--poisson-outer-normal-threshold"
        )
    selected_faces = faces[keep_faces]
    kept_vertex_ids, remapped = np.unique(
        selected_faces.reshape(-1), return_inverse=True
    )
    outer_vertices = vertices[kept_vertex_ids]
    outer_faces = remapped.reshape(-1, 3).astype(np.int64)
    print(
        "-> Poisson outer-layer extraction: kept "
        f"{len(outer_faces)} / {len(faces)} faces and "
        f"{len(outer_vertices)} / {len(vertices)} vertices; "
        f"normal threshold={normal_alignment_threshold:g}"
    )
    return outer_vertices, outer_faces, kept_vertex_ids


def remove_small_surface_components(vertices, faces, min_relative_area=0.005):
    """Remove disconnected Poisson fragments by area relative to the body."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if min_relative_area <= 0:
        return vertices, faces
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    components = trimesh.graph.connected_components(
        mesh.face_adjacency,
        nodes=np.arange(len(faces)),
        min_len=1,
    )
    if len(components) <= 1:
        print("-> Poisson component cleanup: mesh has one component")
        return vertices, faces
    face_areas = np.asarray(mesh.area_faces, dtype=np.float64)
    component_areas = np.asarray(
        [face_areas[component].sum() for component in components],
        dtype=np.float64,
    )
    largest_area = float(component_areas.max())
    keep_component = component_areas >= largest_area * min_relative_area
    kept_face_ids = np.concatenate(
        [
            np.asarray(component, dtype=np.int64)
            for component, keep in zip(components, keep_component)
            if keep
        ]
    )
    kept_faces = faces[kept_face_ids]
    kept_vertex_ids, remapped = np.unique(
        kept_faces.reshape(-1), return_inverse=True
    )
    output_vertices = vertices[kept_vertex_ids]
    output_faces = remapped.reshape(-1, 3).astype(np.int64)
    print(
        "-> Poisson component cleanup: kept "
        f"{int(keep_component.sum())}/{len(components)} components, "
        f"removed {int((~keep_component).sum())} fragments; "
        f"relative area threshold={min_relative_area:g}"
    )
    return output_vertices, output_faces


def write_repair_report(path, stats, repaired_vertices, repaired_faces, args):
    lines = [
        f"input_vertices: {stats['input_vertices']}",
        f"input_faces: {stats['input_faces']}",
        f"removed_faces: {stats['removed_faces']}",
        f"directly_invalid_faces: {stats['directly_invalid_faces']}",
        f"cleanup_rings: {stats['cleanup_rings']}",
        f"contact_only: {stats['contact_only']}",
        f"contact_candidate_faces: {stats['contact_candidate_faces']}",
        f"contact_weight_threshold: {stats['contact_weight_threshold']}",
        f"cleaned_vertices: {stats['cleaned_vertices']}",
        f"cleaned_faces: {stats['cleaned_faces']}",
        f"repair_method: {args.repair_method}",
        f"repaired_vertices: {len(repaired_vertices)}",
        f"repaired_faces: {len(repaired_faces)}",
        f"typical_edge_length: {stats['typical_edge_length']:.10f}",
        f"absolute_edge_limit: {stats['absolute_edge_limit']:.10f}",
        f"maximum_stretch_ratio: {stats['maximum_stretch_ratio']:.10f}",
        f"stretch_threshold: {args.stretch_threshold}",
        f"long_edge_factor: {args.long_edge_factor}",
        f"poisson_depth: {args.poisson_depth}",
        f"poisson_scale: {args.poisson_scale}",
        f"poisson_max_points: {args.poisson_max_points}",
        f"poisson_outer_only: {not args.poisson_use_all_layers}",
        f"poisson_outer_normal_threshold: {args.poisson_outer_normal_threshold}",
        f"poisson_min_component_area_ratio: {args.poisson_min_component_area_ratio}",
        f"max_hole_size: {args.max_hole_size}",
        f"hole_edge_factor: {args.hole_edge_factor}",
        f"local_fill_remesh_iterations: {args.local_fill_remesh_iterations}",
        f"narrow_band_resolution: {args.narrow_band_resolution}",
        f"narrow_band_width: {args.narrow_band_width}",
        f"narrow_band_project_back: {args.narrow_band_project_back}",
        f"poisson_samples_per_node: {args.poisson_samples_per_node}",
        f"poisson_point_weight: {args.poisson_point_weight}",
        f"poisson_iterations: {args.poisson_iterations}",
        f"poisson_preserve_hands: {args.poisson_preserve_hands}",
        f"hand_preserve_source_threshold: {args.hand_preserve_source_threshold}",
        f"hand_preserve_poisson_threshold: {args.hand_preserve_poisson_threshold}",
        "poisson_threads: PyMeshLab default",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    mesh_directory = (
        Path(args.mesh_directory).expanduser()
        if args.mesh_directory
        else None
    )
    motion_path = Path(args.amass_path or args.motion_video)
    motion_name = motion_path.stem
    model_path = Path(args.model_path)
    if mesh_directory is not None:
        if not mesh_directory.is_dir():
            raise FileNotFoundError(
                f"Mesh directory does not exist: {mesh_directory}"
            )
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
        # Match animate_double simplified layout: every result for one motion
        # is stored directly in results/<motion_name>/.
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
            Path(args.output_folder)
            if args.output_folder
            else legacy_output_root
        )
        if args.output_mesh_dir:
            cfg.mesh_dir = Path(args.output_mesh_dir)
            if not args.output_folder:
                cfg.output_root = cfg.mesh_dir.parent
        else:
            cfg.mesh_dir = cfg.output_root / "mesh"
        cfg.video_dir = cfg.output_root / "video"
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
        smplx_dir = Path(args.smplx_dir) if args.smplx_dir else None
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
        source_v,
        source_f,
        engine.smplx_weights.detach().cpu().numpy(),
        target_v,
        target_f,
        args,
    )
    weights, matched, bridge_matched, pairs, pair_distance, donor = result
    debug_path = cfg.mesh_dir / "double_layer_pairs.ply"
    export_pair_debug(debug_path, target_v, pairs, donor)
    initial_match_debug_path = cfg.mesh_dir / "initial_matched_vertices.ply"
    export_initial_match_debug(initial_match_debug_path, target_v, matched)

    full_pose, betas, scale, transl = engine.get_full_pose(params)
    current_a, _ = engine.compute_lbs_matrices(full_pose, betas)
    v_observed = engine.to_tensor(target_v)
    w_observed = engine.to_tensor(weights)
    v_centered = v_observed / (scale + 1e-8) - transl
    centered_np = v_centered.detach().cpu().numpy()
    xpose_path = cfg.mesh_dir / "double_xpose.obj"
    trimesh.Trimesh(
        centered_np, target_f, vertex_colors=colors, process=False
    ).export(xpose_path)

    raw_tpose = engine.apply_lbs(v_centered, w_observed, current_a, inverse=True)
    raw_tpose_np = raw_tpose.detach().cpu().numpy()
    raw_tpose_path = cfg.mesh_dir / "double_tpose.obj"
    trimesh.Trimesh(
        raw_tpose_np, target_f, vertex_colors=colors, process=False
    ).export(raw_tpose_path)

    clean_v, clean_f, kept_ids, removed_face_mask, repair_stats = (
        remove_stretched_long_edge_faces(
            centered_np,
            raw_tpose_np,
            target_f,
            skinning_weights=weights,
            stretch_threshold=args.stretch_threshold,
            long_edge_factor=args.long_edge_factor,
            cleanup_rings=args.cleanup_rings,
            contact_only=not args.global_cleanup,
            contact_weight_threshold=args.contact_weight_threshold,
        )
    )
    clean_weights = weights[kept_ids]
    clean_colors = colors[kept_ids]
    clean_path = cfg.mesh_dir / "double_tpose_clean.obj"
    trimesh.Trimesh(
        clean_v, clean_f, vertex_colors=clean_colors, process=False
    ).export(clean_path)

    attribute_source_v = clean_v
    attribute_source_f = clean_f
    attribute_source_weights = clean_weights
    attribute_source_colors = clean_colors
    if args.repair_method == "narrow-band":
        repaired_v, repaired_f = narrow_band_reconstruct(
            clean_v,
            clean_f,
            resolution=args.narrow_band_resolution,
            band=args.narrow_band_width,
            project_back=args.narrow_band_project_back,
            device=args.device,
        )
    elif args.repair_method == "local-fill":
        repaired_v, repaired_f = close_cut_boundaries(
            clean_v,
            clean_f,
            max_hole_size=args.max_hole_size,
            hole_edge_factor=args.hole_edge_factor,
            remesh_iterations=args.local_fill_remesh_iterations,
        )
    elif args.repair_method == "poisson":
        poisson_v = clean_v
        poisson_f = clean_f
        if not args.poisson_use_all_layers:
            smplx_tpose = (
                engine.shaped_smplx_vertices(betas)[0].detach().cpu().numpy()
            )
            poisson_v, poisson_f, poisson_vertex_ids = (
                extract_outer_layer_for_poisson(
                    clean_v,
                    clean_f,
                    smplx_tpose,
                    engine.model.faces,
                    normal_alignment_threshold=(
                        args.poisson_outer_normal_threshold
                    ),
                )
            )
            attribute_source_v = poisson_v
            attribute_source_f = poisson_f
            attribute_source_weights = clean_weights[poisson_vertex_ids]
            attribute_source_colors = clean_colors[poisson_vertex_ids]
        repaired_v, repaired_f = screened_poisson_reconstruct(
            poisson_v,
            poisson_f,
            depth=args.poisson_depth,
            scale=args.poisson_scale,
            max_points=args.poisson_max_points,
            samples_per_node=args.poisson_samples_per_node,
            point_weight=args.poisson_point_weight,
            iterations=args.poisson_iterations,
        )
        repaired_v, repaired_f = remove_small_surface_components(
            repaired_v,
            repaired_f,
            min_relative_area=args.poisson_min_component_area_ratio,
        )
    else:
        repaired_v, repaired_f = clean_v, clean_f
        print("-> leaving cut self-contact boundaries open")
    repaired_weights, repaired_colors = transfer_reconstructed_attributes(
        attribute_source_v,
        attribute_source_f,
        attribute_source_weights,
        attribute_source_colors,
        repaired_v,
    )
    if args.repair_method == "poisson" and args.poisson_preserve_hands:
        (
            repaired_v,
            repaired_f,
            repaired_weights,
            repaired_colors,
        ) = preserve_original_hands_after_poisson(
            clean_v,
            clean_f,
            clean_weights,
            clean_colors,
            repaired_v,
            repaired_f,
            repaired_weights,
            repaired_colors,
            source_threshold=args.hand_preserve_source_threshold,
            poisson_threshold=args.hand_preserve_poisson_threshold,
        )
    repaired_tpose_path = cfg.mesh_dir / "double_tpose_repaired.obj"
    trimesh.Trimesh(
        repaired_v,
        repaired_f,
        vertex_colors=repaired_colors,
        process=False,
    ).export(repaired_tpose_path)

    np.savez_compressed(
        weight_path,
        V=repaired_v.astype(np.float32),
        f=repaired_f.astype(np.int64),
        weights=repaired_weights,
        colors=repaired_colors,
        coordinate_space=np.asarray("tpose"),
        source_vertex_count=np.asarray(len(target_v), dtype=np.int64),
        source_face_count=np.asarray(len(target_f), dtype=np.int64),
        matched_vertex_count=np.asarray(matched.sum(), dtype=np.int64),
        bridge_matched_vertex_count=np.asarray(
            bridge_matched.sum(), dtype=np.int64
        ),
        bridge_pair_count=np.asarray(len(pairs), dtype=np.int64),
        removed_tpose_face_count=np.asarray(
            removed_face_mask.sum(), dtype=np.int64
        ),
    )
    report_path = cfg.mesh_dir / "tpose_repair_report.txt"
    write_repair_report(report_path, repair_stats, repaired_v, repaired_f, args)

    if args.repair_only:
        print(
            "-> repair-only requested; saved repaired T-pose, weights, and "
            f"report under {cfg.mesh_dir}"
        )
        return

    repaired_v_tpose = engine.to_tensor(repaired_v)
    repaired_w = engine.to_tensor(repaired_weights)
    animate_and_render(
        engine=engine,
        v_tpose=repaired_v_tpose,
        weights=repaired_w,
        faces=repaired_f,
        vertex_colors=repaired_colors,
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
            v_tpose=repaired_v_tpose,
            weights=repaired_w,
            faces=repaired_f,
            vertex_colors=repaired_colors,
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
            save_sheet=args.comparison_sheet,
        )
    print(f"-> raw T-pose saved to {raw_tpose_path}")
    print(f"-> cleaned T-pose saved to {clean_path}")
    print(f"-> repaired T-pose saved to {repaired_tpose_path}")
    print(f"-> repaired rig data saved to {weight_path}")
    print(f"-> repair report saved to {report_path}")
    print(f"-> saved animation to {video_path}")
    if comparison_path is not None:
        print(f"-> saved rendered frame images to {comparison_output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Drive and repair a TRELLIS mesh. Simplified usage: "
            "new_animate_double.py <mesh_directory> <AMASS.npz-or-video>."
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
        help="Colored double-layer character mesh to animate (OBJ or GLB).",
    )
    parser.add_argument(
        "--converted-obj",
        help="Converted OBJ path; defaults to mesh/converted_input under the output directory.",
    )
    parser.add_argument("--smplx-dir", help="Directory containing the fitted SMPL-X mesh and parameters.")
    parser.add_argument(
        "--output-video", "--video-path", dest="output_video",
        help="Full output MP4 path.",
    )
    parser.add_argument("--output-mesh-dir", help="Output directory for intermediate meshes and diagnostics.")
    parser.add_argument("--save-driven-meshes", action="store_true")
    parser.add_argument(
        "--render-frame-comparison",
        action="store_true",
        help="Save interval-frame SMPL-X/mesh PNGs without saving per-frame OBJs.",
    )
    parser.add_argument("--driven-mesh-interval", type=int, default=100)
    parser.add_argument("--driven-mesh-output-dir")
    parser.add_argument(
        "--comparison-image-size",
        type=int,
        default=1600,
        help="Square resolution of individual SMPL-X/mesh PNGs (default: 1600).",
    )
    parser.add_argument("--comparison-tile-size", type=int, default=256)
    parser.add_argument("--comparison-columns", type=int, default=8)
    parser.add_argument(
        "--comparison-sheet",
        action="store_true",
        help="Also generate contact sheets; disabled by default to limit memory use.",
    )
    parser.add_argument(
        "--output-weights",
        help="Output path for the repaired mesh skinning-weight NPZ.",
    )
    parser.add_argument(
        "--repair-only",
        action="store_true",
        help=(
            "Save double_tpose_repaired.obj, skinning weights, and the repair report, "
            "then exit without animation or rendering for quick parameter comparisons."
        ),
    )
    parser.add_argument("--input-id", default=None)
    parser.add_argument("--input-folder", default=".")
    parser.add_argument(
        "--model-path",
        default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/models"),
    )
    parser.add_argument("--output-folder")
    parser.add_argument("--source-mesh")
    parser.add_argument("--params")
    parser.add_argument("--device", default="cuda")
    motion_group = parser.add_mutually_exclusive_group()
    motion_group.add_argument("--amass-path")
    motion_group.add_argument("--motion-video")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--output-fps", type=float)
    parser.add_argument("--render-width", type=int, default=800)
    parser.add_argument("--render-height", type=int, default=800)
    parser.add_argument("--camera-distance", type=float, default=3.5)
    parser.add_argument("--camera-zoom", type=float, default=1.7)
    parser.add_argument(
        "--amass-camera-mode",
        choices=("first-frame-front", "fixed-x", "follow-root"),
        default="first-frame-front",
    )
    parser.add_argument("--lhm-root", default=None)
    parser.add_argument("--lhm-model-path")
    parser.add_argument(
        "--lhm-fitting-steps", type=int, nargs=2,
        metavar=("STAGE1", "STAGE2"), default=[30, 50],
    )
    parser.add_argument("--lhm-kp-mode", default="vitpose")
    parser.add_argument("--visualize-motion-fit", action="store_true")

    parser.add_argument("--match-distance", type=float, default=0.05)
    parser.add_argument("--normal-angle-threshold", type=float, default=35.0)
    parser.add_argument("--layer-min-distance", type=float, default=0.00005)
    parser.add_argument("--layer-max-distance", type=float, default=0.015)
    parser.add_argument("--layer-k", type=int, default=24)
    parser.add_argument("--layer-normal-angle", type=float, default=30.0)
    parser.add_argument("--layer-normal-alignment", type=float, default=0.8)
    parser.add_argument("--bridge-weight", type=float, default=20.0)
    parser.add_argument("--bridge-iterations", type=int, default=30)
    parser.add_argument("--bridge-alpha", type=float, default=0.8)

    repair = parser.add_argument_group("T-pose self-contact cleanup and repair")
    repair.add_argument(
        "--repair-method",
        choices=("narrow-band", "local-fill", "poisson", "open"),
        default="poisson",
        help=(
            "Completion method after removing stretched faces. poisson (default) extracts "
            "the narrow-band outer layer before continuous reconstruction; narrow-band "
            "keeps the shell; local-fill closes boundaries; open leaves holes unfilled."
        ),
    )
    repair.add_argument(
        "--stretch-threshold", type=float, default=3.0,
        help="Remove T-pose faces whose edge stretch exceeds this ratio; 0 disables it.",
    )
    repair.add_argument(
        "--long-edge-factor", type=float, default=8.0,
        help="Remove faces with edges above this multiple of the median T-pose edge; 0 disables it.",
    )
    repair.add_argument(
        "--cleanup-rings",
        type=int,
        default=3,
        help=(
            "Number of neighboring face rings removed around anomalous torso/arm seeds "
            "to clear residual contact fragments (default: 2)."
        ),
    )
    repair.add_argument(
        "--contact-weight-threshold",
        type=float,
        default=0.15,
        help="Minimum grouped skinning weight for torso/arm contact faces (default: 0.15).",
    )
    repair.add_argument(
        "--global-cleanup",
        action="store_true",
        help="Disable torso/arm semantic masking and apply legacy long-edge cleanup globally.",
    )
    repair.add_argument("--poisson-depth", type=int, default=10)
    repair.add_argument("--poisson-scale", type=float, default=1.1)
    repair.add_argument(
        "--poisson-max-points",
        type=int,
        default=300000,
        help="Maximum oriented points for Poisson (default: 300000; 0 means unlimited).",
    )
    repair.add_argument(
        "--poisson-samples-per-node",
        type=float,
        default=1.5,
        help=(
            "Minimum Screened Poisson sample density per octree node; smaller values "
            "retain more detail (PyMeshLab default: 1.5)."
        ),
    )
    repair.add_argument(
        "--poisson-point-weight",
        type=float,
        default=4.0,
        help=(
            "Screened Poisson interpolation weight for input points; increasing it reduces "
            "surface drift in intact regions such as fingers (PyMeshLab default: 4)."
        ),
    )
    repair.add_argument(
        "--poisson-iterations",
        type=int,
        default=8,
        help="Screened Poisson solver iterations (PyMeshLab default: 8).",
    )
    repair.add_argument(
        "--poisson-preserve-hands",
        action="store_true",
        help=(
            "Remove reconstructed Poisson hands and restore cleaned source hands and wrists "
            "to preserve finger gaps; use a semantic wrist overlap to avoid visible seams."
        ),
    )
    repair.add_argument(
        "--hand-preserve-source-threshold",
        type=float,
        default=0.02,
        help="Minimum hand skinning weight for retaining source hand/wrist faces (default: 0.02).",
    )
    repair.add_argument(
        "--hand-preserve-poisson-threshold",
        type=float,
        default=0.10,
        help="Minimum hand skinning weight for removing Poisson hand faces (default: 0.10).",
    )
    repair.add_argument(
        "--poisson-use-all-layers",
        action="store_true",
        help="Legacy mode: use both narrow-band layers for Poisson; the default uses only the outer layer.",
    )
    repair.add_argument(
        "--poisson-outer-normal-threshold",
        type=float,
        default=-0.1,
        help="Minimum outer-layer face cosine against SMPL-X outward normals (default: -0.1).",
    )
    repair.add_argument(
        "--poisson-min-component-area-ratio",
        type=float,
        default=0.005,
        help=(
            "Remove disconnected Poisson fragments whose area is below this fraction of "
            "the largest component (default: 0.005; 0 disables cleanup)."
        ),
    )
    repair.add_argument(
        "--max-hole-size",
        type=int,
        default=10000,
        help="Maximum boundary-loop edge count closed by local-fill (default: 10000).",
    )
    repair.add_argument(
        "--hole-edge-factor",
        type=float,
        default=1.5,
        help="Hole-fill target edge length as a multiple of the local median (default: 1.5).",
    )
    repair.add_argument(
        "--local-fill-remesh-iterations",
        type=int,
        default=10,
        help=(
            "Isotropic-remeshing iterations applied only to new local-fill patches "
            "(default: 10; 0 preserves legacy direct caps)."
        ),
    )
    repair.add_argument(
        "--narrow-band-resolution",
        type=int,
        default=512,
        help="Narrow-band Dual Contouring resolution (default: 512).",
    )
    repair.add_argument(
        "--narrow-band-width",
        type=float,
        default=1.0,
        help="Narrow-band width corresponding to to_glb remesh_band (default: 1).",
    )
    repair.add_argument(
        "--narrow-band-project-back",
        type=float,
        default=0.0,
        help="Reprojection strength, matching the example_lora export default of 0.",
    )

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
    if args.comparison_image_size < 64:
        parser.error("--comparison-image-size must be at least 64")
    if args.comparison_tile_size < 64:
        parser.error("--comparison-tile-size must be at least 64")
    if args.comparison_columns < 1:
        parser.error("--comparison-columns must be at least 1")
    if args.camera_zoom <= 0:
        parser.error("--camera-zoom must be positive")
    if args.stretch_threshold < 0 or args.long_edge_factor < 0:
        parser.error("cleanup thresholds must be non-negative")
    if args.stretch_threshold == 0 and args.long_edge_factor == 0:
        parser.error("at least one cleanup threshold must be enabled")
    if args.poisson_depth < 1:
        parser.error("--poisson-depth must be positive")
    if args.poisson_scale <= 0:
        parser.error("--poisson-scale must be positive")
    if args.poisson_max_points < 0:
        parser.error("--poisson-max-points must be non-negative")
    if args.poisson_samples_per_node <= 0:
        parser.error("--poisson-samples-per-node must be positive")
    if args.poisson_point_weight <= 0:
        parser.error("--poisson-point-weight must be positive")
    if args.poisson_iterations <= 0:
        parser.error("--poisson-iterations must be positive")
    if not 0.0 <= args.hand_preserve_source_threshold <= 1.0:
        parser.error("--hand-preserve-source-threshold must be in [0, 1]")
    if not 0.0 <= args.hand_preserve_poisson_threshold <= 1.0:
        parser.error("--hand-preserve-poisson-threshold must be in [0, 1]")
    if (
        args.hand_preserve_source_threshold
        >= args.hand_preserve_poisson_threshold
    ):
        parser.error(
            "--hand-preserve-source-threshold must be smaller than "
            "--hand-preserve-poisson-threshold to create an overlap band"
        )
    if not -1.0 <= args.poisson_outer_normal_threshold <= 1.0:
        parser.error("--poisson-outer-normal-threshold must be in [-1, 1]")
    if not 0.0 <= args.poisson_min_component_area_ratio <= 1.0:
        parser.error("--poisson-min-component-area-ratio must be in [0, 1]")
    if args.max_hole_size < 3:
        parser.error("--max-hole-size must be at least 3")
    if args.cleanup_rings < 0:
        parser.error("--cleanup-rings must be non-negative")
    if not 0.0 <= args.contact_weight_threshold <= 0.5:
        parser.error("--contact-weight-threshold must be in [0, 0.5]")
    if args.hole_edge_factor <= 0:
        parser.error("--hole-edge-factor must be positive")
    if args.local_fill_remesh_iterations < 0:
        parser.error("--local-fill-remesh-iterations must be non-negative")
    if args.narrow_band_resolution < 32:
        parser.error("--narrow-band-resolution must be at least 32")
    if args.narrow_band_width <= 0:
        parser.error("--narrow-band-width must be positive")
    if not 0.0 <= args.narrow_band_project_back <= 1.0:
        parser.error("--narrow-band-project-back must be in [0, 1]")
    return args


if __name__ == "__main__":
    run(parse_args())
