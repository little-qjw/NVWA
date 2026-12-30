import argparse
import csv
import re
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree  
from plyfile import PlyData, PlyElement
from tqdm import tqdm


def load_mesh_with_uv(obj_path):

    mesh = trimesh.load(obj_path, process=False, maintain_order=True)
    verts = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32))
    faces = torch.from_numpy(np.asarray(mesh.faces, dtype=np.int64))
    

    uvcoords_np = []
    vertex_to_uv = {}
    with open(obj_path, 'r') as f:
        for line in f:
            if line.startswith('vt '):
                parts = line.strip().split()
                uvcoords_np.append([float(parts[1]), float(parts[2])])
            elif line.startswith('f '):
                parts = line.strip().split()[1:]
                for part in parts:
                    splits = part.split('/')
                    v_idx = int(splits[0]) - 1
                    if len(splits) >= 2 and splits[1]:
                        uv_idx = int(splits[1]) - 1
                        if v_idx not in vertex_to_uv:
                            vertex_to_uv[v_idx] = uv_idx
                            
    uvcoords_np = np.array(uvcoords_np)
    num_vertices = len(verts)
    uv_coords = np.zeros((num_vertices, 2))
    for v_idx in range(num_vertices):
        if v_idx in vertex_to_uv:
            uv_coords[v_idx] = uvcoords_np[vertex_to_uv[v_idx]]
            
    uvcoords = torch.from_numpy(uv_coords).float()
    return verts, faces, uvcoords


def uv_to_color(uvcoords):
    """Map UV coordinates directly to RGB values as (u, v, 1)."""
    vertex_uv = uvcoords * 2 - 1 
    return torch.cat([vertex_uv, torch.ones(vertex_uv.shape[0], 1)], dim=1)


def load_mesh_geometry(mesh_path):
    """Load mesh geometry only; cKDTree uses spatial coordinates, not normals."""
    mesh = trimesh.load(mesh_path, process=False)
    verts = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32))
    faces = torch.from_numpy(np.asarray(mesh.faces, dtype=np.int64))
    return verts, faces


def transfer_color_kdtree(raw_verts, pose_verts, pose_colors):
    """
    Use scipy.spatial.cKDTree instead of PyTorch3D knn_points.
    This is a CPU-only nearest-neighbor query and is fast for this use case.
    """

    raw_v_np = raw_verts.cpu().numpy()
    pose_v_np = pose_verts.cpu().numpy()

    # Build the KDTree and query nearest neighbors.
    tree = cKDTree(pose_v_np)
    distances, indices = tree.query(raw_v_np)

    # Gather colors from the nearest vertices.
    res = pose_colors[indices]
    return res.cpu()


def normalize_with_reference_mesh(reference_verts, target_verts):
    ref_min = reference_verts.min(dim=0).values
    ref_max = reference_verts.max(dim=0).values
    ref_center = (ref_min + ref_max) * 0.5
    ref_scale = (ref_max - ref_min).max()
    if torch.isclose(ref_scale, torch.tensor(0.0, dtype=ref_scale.dtype)):
        raise ValueError("Reference mesh has zero scale")
    return (target_verts - ref_center) / ref_scale, ref_center, ref_scale


def save_ply_with_color(path, verts, faces, colors):
    verts_np = verts.cpu().numpy()
    faces_np = faces.cpu().numpy()
    color_np = colors.cpu().numpy()
    color_np = (color_np + 1.0) / 2.0
    color_np = np.clip(color_np * 255, 0, 255).astype(np.uint8)

    if color_np.shape[1] == 3:
        alpha = np.full((color_np.shape[0], 1), 255, dtype=np.uint8)
        color_np = np.concatenate([color_np, alpha], axis=1)

    vertex_all = np.empty(
        verts_np.shape[0],
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("alpha", "u1"),
        ],
    )
    vertex_all["x"] = verts_np[:, 0]
    vertex_all["y"] = verts_np[:, 1]
    vertex_all["z"] = verts_np[:, 2]
    vertex_all["red"] = color_np[:, 0]
    vertex_all["green"] = color_np[:, 1]
    vertex_all["blue"] = color_np[:, 2]
    vertex_all["alpha"] = color_np[:, 3]

    face_all = np.empty(faces_np.shape[0], dtype=[("vertex_indices", "i4", (3,))])
    face_all["vertex_indices"] = faces_np

    ply = PlyData(
        [
            PlyElement.describe(vertex_all, "vertex"),
            PlyElement.describe(face_all, "face"),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ply.write(path)

def save_obj_with_color(path, verts, faces, colors):
    """
    Export an OBJ mesh with vertex colors using trimesh.
    """
    verts_np = verts.cpu().numpy()
    faces_np = faces.cpu().numpy()
    color_np = colors.cpu().numpy()
    
    # Map colors from [-1, 1] to [0, 255].
    color_np = (color_np + 1.0) / 2.0
    color_np = np.clip(color_np * 255, 0, 255).astype(np.uint8)

    # Most OBJ vertex-color readers support RGB only, so drop alpha if present.
    if color_np.shape[1] == 4:
        color_np = color_np[:, :3]

    # Keep the original vertex order by disabling trimesh processing.
    mesh = trimesh.Trimesh(
        vertices=verts_np, 
        faces=faces_np, 
        vertex_colors=color_np, 
        process=False
    )
    
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path))

def normalize_mesh_name(mesh_name, local_path):
    mesh_name = (mesh_name or "").strip()
    local_stem = Path(local_path).stem
    if not mesh_name or mesh_name != local_stem:
        mesh_name = local_stem
    return mesh_name


def derive_item_folder(mesh_name, local_path):
    prefix = "result_clr_scale4_"
    if mesh_name.startswith(prefix):
        return mesh_name[len(prefix):]

    match = re.search(r"(image_\d+_rmbg_out)", mesh_name)
    if match:
        return match.group(1)

    parent_name = Path(local_path).parent.name
    match = re.search(r"(image_\d+_rmbg_out)", parent_name)
    if match:
        return match.group(1)

    raise ValueError(f"Cannot derive item folder from mesh name: {mesh_name}")


def resolve_raw_mesh_path(local_path):
    local_path = Path(local_path)
    local_mesh_path = Path(str(local_path).replace("/mesh/", "/local_mesh/"))
    if local_mesh_path.exists():
        return local_mesh_path
    return local_path


def process_row(row, smplx_root, output_dir, template_vertex_uv_color, dry_run=False):
    """Process one mesh row using CPU-based cKDTree color transfer."""
    local_path = row.get("local_path", "").strip()
    if not local_path:
        return "empty_path"

    mesh_name = normalize_mesh_name(row.get("mesh", ""), local_path)
    item_folder = derive_item_folder(mesh_name, local_path)

    raw_mesh_path = resolve_raw_mesh_path(local_path)
    smplx_obj_path = smplx_root / f"{mesh_name}.obj"

    if not raw_mesh_path.exists():
        return f"skip_missing_raw: {raw_mesh_path}"
    if not smplx_obj_path.exists():
        return f"skip_missing_smplx: {smplx_obj_path}"

    # Load vertices and faces only; normals are not needed for KDTree transfer.
    raw_verts, raw_faces = load_mesh_geometry(raw_mesh_path)
    smplx_verts, _ = load_mesh_geometry(smplx_obj_path)

    if smplx_verts.shape[0] != template_vertex_uv_color.shape[0]:
        return f"skip_mismatch_vertices: {mesh_name}"

    # Normalize the output mesh with respect to the raw mesh bounds.
    raw_verts_norm, raw_center, raw_scale = normalize_with_reference_mesh(raw_verts, raw_verts)
    # smplx_verts_norm = normalize_with_reference_mesh(raw_verts, smplx_verts)

    # # Compute transferred colors with cKDTree on normalized vertices.
    # mapped_colors = transfer_color_kdtree(
    #     raw_verts=raw_verts_norm,
    #     pose_verts=smplx_verts_norm,
    #     pose_colors=template_vertex_uv_color
    # )
    mapped_colors = transfer_color_kdtree(
        raw_verts=raw_verts,
        pose_verts=smplx_verts,
        pose_colors=template_vertex_uv_color
    )


    save_root = Path("./uv_mesh_dry") if dry_run else output_dir
    print(f"Saving UV-colored mesh: {mesh_name} -> {save_root}")
    save_path = save_root / f"{mesh_name}.ply" 
    
    save_ply_with_color(save_path, raw_verts_norm, raw_faces, mapped_colors)
    return "success"


def process_row_wrapper(args):
    row, smplx_root, output_dir, template_vertex_uv_color, dry_run = args
    try:
        status = process_row(row, smplx_root, output_dir, template_vertex_uv_color, dry_run)
        return status
    except Exception as e:
        mesh_name = row.get("mesh", "unknown")
        return f"error_{mesh_name}: {str(e)}"


def main():
    parser = argparse.ArgumentParser(
        description="Transfer SMPL-X UV colors onto raw meshes using cKDTree (CPU-based)"
    )
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--metadata_csv", type=str, default=None)
    parser.add_argument("--template_uv_obj", type=str, default="smplx_estimate/SMPLX-Params/models/smplx_uv.obj", 
                        help="Path to the template UV OBJ file")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--workers", type=int, default=None, help="Number of CPU workers")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    metadata_csv = Path(args.metadata_csv) if args.metadata_csv else root_dir / "metadata.csv"
    smplx_root = root_dir / "smplx"
    output_dir = Path(args.output_dir) if args.output_dir else root_dir / "uv_mesh"
    template_uv_path = Path(args.template_uv_obj)

    if not metadata_csv.exists():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_csv}")
    if not smplx_root.exists():
        raise FileNotFoundError(f"smplx root not found: {smplx_root}")
    if not template_uv_path.exists():
        raise FileNotFoundError(f"template uv obj not found: {template_uv_path}")

    print("Loading Template UV Obj...")
    _, _, template_uvcoords = load_mesh_with_uv(template_uv_path)
    template_vertex_uv_color = uv_to_color(template_uvcoords)

    print("Reading metadata.csv...")
    with open(metadata_csv, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    total_items = len(rows)
    print(f"Total items to process: {total_items}")

    # Build tasks; all work is CPU-based.
    tasks = []
    for row in rows:
        tasks.append((row, smplx_root, output_dir, template_vertex_uv_color, args.dry_run))

    # Use all CPU cores by default because transfer is handled by CPU KDTree queries.
    num_workers = args.workers if args.workers is not None else multiprocessing.cpu_count()
    print(f"Starting ProcessPoolExecutor with {num_workers} CPU workers...")

    # Run the jobs in parallel.
    success_count = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_row_wrapper, task): task for task in tasks}
        
        with tqdm(total=total_items, desc="Processing Meshes") as pbar:
            for future in as_completed(futures):
                status = future.result()
                if status != "success" and status != "empty_path":
                    tqdm.write(f"[{status}]")
                elif status == "success":
                    success_count += 1
                pbar.update(1)

    print(f"\n[DONE] Processed successfully: {success_count} / {total_items}")


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()
