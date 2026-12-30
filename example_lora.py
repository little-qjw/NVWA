"""
Example: run inference with a LoRA-finetuned or fully finetuned model.

"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Can save GPU memory
import argparse
import json
import hashlib

# The GPU must be selected before importing torch. Parse only --gpu-id here;
# all remaining arguments are parsed together below.
_gpu_parser = argparse.ArgumentParser(add_help=False)
_gpu_parser.add_argument('--gpu-id', type=int)
_gpu_args, _ = _gpu_parser.parse_known_args()
if _gpu_args.gpu_id is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(_gpu_args.gpu_id)

import cv2
import imageio
from PIL import Image
import torch
from trellis2.pipelines import LoraTrellis2ImageTo3DPipeline
from trellis2.utils import render_utils
from trellis2.renderers import EnvMap
import o_voxel
import gc
import csv
from pathlib import Path


from typing import *
from tqdm import tqdm
import numpy as np
import torch
import trimesh
import trimesh.visual
from flex_gemm.ops.grid_sample import grid_sample_3d
import cumesh


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def parse_args():
    parser = argparse.ArgumentParser(description='Generate meshes and videos from images with TRELLIS.2.')
    parser.add_argument(
        '--input-image',
        type=Path,
        action='append',
        default=None,
        help=(
            'Specify an image path directly without requiring metadata.csv. '
            'Repeat this option to process multiple images.'
        ),
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        default=None,
        help='Input image directory; required without --input-image and scanned recursively.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('outputs'),
        help='Output root (default: ./outputs, relative to the working directory).',
    )
    parser.add_argument(
        '--metadata-csv',
        type=Path,
        default=None,
        help='CSV with image and local_path columns; defaults to input-dir/metadata.csv.',
    )
    parser.add_argument(
        '--gpu-id',
        type=int,
        required=True,
        help='Physical GPU index used by this process.',
    )
    parser.add_argument(
        '--image-names',
        nargs='*',
        default=None,
        help='Image names separated by spaces or commas; defaults to all CSV records.',
    )
    parser.add_argument(
        '--image-list',
        type=Path,
        default=None,
        help='Text file with one image name per line; may be combined with --image-names.',
    )
    parser.add_argument(
        '--start-index',
        type=int,
        default=None,
        help='Inclusive start index in CSV order (default: 0).',
    )
    parser.add_argument(
        '--end-index',
        type=int,
        default=None,
        help='Exclusive end index in CSV order (default: number of CSV records).',
    )
    parser.add_argument(
        '--model-dir',
        type=Path,
        default=None,
        help='TRELLIS.2 base model directory; defaults to pretrained/TRELLIS.2-4B.',
    )
    parser.add_argument(
        '--weights-config',
        type=Path,
        default=None,
        help='JSON containing lora_paths and full_paths.',
    )
    parser.add_argument(
        '--pipeline-config',
        default='pipeline.json',
        help='Pipeline config filename inside --model-dir.',
    )
    parser.add_argument(
        '--check-reference', type=Path, metavar='JSON',
        help='Check a single input against a generation reference and exit before rendering.',
    )
    return parser.parse_args()


def load_metadata(metadata_csv: Path) -> Dict[str, Path]:
    with metadata_csv.open('r', encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {'image', 'local_path'}.issubset(reader.fieldnames):
            raise ValueError(f'{metadata_csv} must contain image and local_path columns')

        records: Dict[str, Path] = {}
        for row_number, row in enumerate(reader, start=2):
            image_name = (row.get('image') or '').strip()
            local_path = (row.get('local_path') or '').strip()
            if not image_name or not local_path:
                raise ValueError(f'Empty image/local_path at CSV row {row_number}')
            if Path(image_name).name != image_name:
                raise ValueError(f'Invalid image name at CSV row {row_number}: {image_name}')
            if image_name in records:
                raise ValueError(f'Duplicate image name in CSV: {image_name}')
            image_path = Path(local_path).expanduser()
            if not image_path.is_absolute():
                image_path = metadata_csv.parent / image_path
            records[image_name] = image_path.resolve()
    return records


def parse_selected_names(args, records: Dict[str, Path]) -> List[str]:
    selected_names: List[str] = []
    if args.image_names:
        for value in args.image_names:
            selected_names.extend(name.strip() for name in value.split(',') if name.strip())
    if args.image_list:
        with args.image_list.expanduser().open('r', encoding='utf-8') as file:
            selected_names.extend(
                line.strip() for line in file if line.strip() and not line.lstrip().startswith('#')
            )
    if not selected_names:
        return list(records)

    # Preserve the user-specified order while removing duplicates.
    selected_names = list(dict.fromkeys(selected_names))
    missing = [name for name in selected_names if name not in records]
    if missing:
        raise ValueError(f'Image names not found in metadata CSV: {missing}')
    return selected_names

def to_glb(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, slice],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    decimation_target: int = 1000000,
    remesh: bool = False,
    remesh_band: float = 1,
    remesh_project: float = 0.9,
    verbose: bool = False,
    use_tqdm: bool = False,
):
    """
    Convert an extracted mesh to a GLB file using Vertex Colors.
    """
    # --- Input Normalization (AABB, Voxel Size, Grid Size) ---
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
    assert aabb.dim() == 2, f"aabb must be a 2D tensor, but got {aabb.shape}"
    assert aabb.size(0) == 2, f"aabb must have 2 rows, but got {aabb.size(0)}"
    assert aabb.size(1) == 3, f"aabb must have 3 columns, but got {aabb.size(1)}"

    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    
    assert isinstance(voxel_size, torch.Tensor)
    assert voxel_size.dim() == 1 and voxel_size.size(0) == 3
    assert isinstance(grid_size, torch.Tensor)
    assert grid_size.dim() == 1 and grid_size.size(0) == 3
    
    if use_tqdm:
        pbar = tqdm(total=5, desc="Extracting GLB (Vertex Color)")
    if verbose:
        print(f"Original mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces")

    vertices = vertices.cuda()
    faces = faces.cuda()
    
    mesh = cumesh.CuMesh()
    mesh.init(vertices, faces)
    
    # Older CuMesh builds can launch an empty kernel when a mesh has no
    # boundary edges (connectivity) or no fillable boundary loops (cleanup).
    # Only the remeshing path can reconstruct from the original triangles.
    try:
        mesh.fill_holes(max_hole_perimeter=3e-2)
    except RuntimeError as exc:
        message = str(exc)
        if not (remesh and "[CuMesh]" in message
                and ("clean_up.cu" in message or "connectivity.cu" in message)
                and "invalid configuration argument" in message):
            raise
        torch.cuda.synchronize(vertices.device)
        print("[Warning] CuMesh fill_holes failed with an invalid kernel configuration. "
              "Remeshing the original triangles.", flush=True)
        mesh = cumesh.CuMesh()
        mesh.init(vertices, faces)
    vertices, faces = mesh.read()
    if use_tqdm:
        pbar.update(1)
        
    if use_tqdm:
        pbar.set_description("Building BVH")
    bvh = cumesh.cuBVH(vertices, faces)
    if use_tqdm:
        pbar.update(1)
        
    if use_tqdm:
        pbar.set_description("Cleaning mesh")
    
    # --- Remeshing / Simplification Pipeline ---
    if not remesh:
        mesh.simplify(decimation_target * 3, verbose=verbose)
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
        mesh.fill_holes(max_hole_perimeter=3e-2)
            
        mesh.simplify(decimation_target, verbose=verbose)
        
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
        mesh.fill_holes(max_hole_perimeter=3e-2)
        mesh.unify_face_orientations()
    else:
        center = aabb.mean(dim=0)
        scale = (aabb[1] - aabb[0]).max().item()
        resolution = grid_size.max().item()
        
        mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(
            vertices, faces,
            center = center,
            scale = (resolution + 3 * remesh_band) / resolution * scale,
            resolution = resolution,
            band = remesh_band,
            project_back = remesh_project, 
            verbose = verbose,
            bvh = bvh,
        ))
        mesh.simplify(decimation_target, verbose=verbose)
    
    if use_tqdm:
        pbar.update(1)
        
    # --- Vertex Attribute Sampling ---
    if use_tqdm:
        pbar.set_description("Sampling attributes to vertices")
        
    out_vertices, out_faces = mesh.read()
    out_vertices = out_vertices.cuda()
    out_faces = out_faces.cuda()
    
    mesh.compute_vertex_normals()
    out_normals = mesh.read_vertex_normals()
    
    # Map these positions back to the *original* high-res mesh to get accurate attributes
    _, face_id, uvw = bvh.unsigned_distance(out_vertices, return_uvw=True)
    orig_tri_verts = vertices[faces[face_id.long()]] 
    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)
    
    # Trilinear sampling from the attribute volume for vertices
    sampled_attrs = grid_sample_3d(
        attr_volume,
        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
        shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),
        grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3),
        mode='trilinear',
    )
    
    # Ensure dimensions match (N, C)
    sampled_attrs = sampled_attrs.reshape(valid_pos.shape[0], -1)
    
    if use_tqdm:
        pbar.update(1)
        pbar.set_description("Finalizing mesh")

    # Extract BaseColor and Alpha directly into vertex colors
    base_color = np.clip(sampled_attrs[..., attr_layout['base_color']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    alpha = np.clip(sampled_attrs[..., attr_layout['alpha']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    
    # Concat to (N, 4) array
    vertex_colors_np = np.concatenate([base_color, alpha], axis=-1)
    
    # --- Coordinate System Conversion & Final Object ---
    vertices_np = out_vertices.cpu().numpy()
    faces_np = out_faces.cpu().numpy()
    normals_np = out_normals.cpu().numpy()
    
    # Swap Y and Z axes, invert Y
    vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]
    normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2], -normals_np[:, 1]
    
    textured_mesh = trimesh.Trimesh(
        vertices=vertices_np,
        faces=faces_np,
        vertex_normals=normals_np,
        vertex_colors=vertex_colors_np,
        process=False
    )
    
    if use_tqdm:
        pbar.update(1)
        pbar.close()
    
    return textured_mesh


def check_reference_output(reference, mesh, uv_mesh, output_dir):
    """Compare decoded tensors before GPU remeshing and GLB serialization."""
    actual = {}
    for stage, obj in (('decode_latent', mesh), ('decode_uv_latent', uv_mesh)):
        for key in ('vertices', 'faces', 'attrs'):
            tensor = getattr(obj, key).detach().contiguous().cpu()
            actual[f'{stage}.{key}'] = {
                'dtype': str(tensor.dtype),
                'shape': list(tensor.shape),
                'sha256': hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest(),
            }
    if set(actual) != set(reference['outputs']):
        raise ValueError('The reference must describe all six decoded tensors.')
    different = []
    for name, item in actual.items():
        match = item == reference['outputs'][name]
        print('MATCH' if match else 'DIFFERENT', name, item['shape'], item['sha256'])
        if not match:
            different.append(name)
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, seed=reference['seed'], pipeline='1024',
                  image_sha256=reference['image_sha256'], outputs=actual,
                  different=different)
    path = output_dir / 'generation_check.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Generation report:', path)
    if different:
        raise SystemExit('Decoded output differs from the reference. Compare GPU, PyTorch, '
                         'CUDA and model hashes. See the report for details.')
    print('All six decoded tensors match the reference.')


args = parse_args()
script_dir = Path(__file__).resolve().parent
output_dir = args.output_dir.expanduser().resolve()
if args.input_image:
    if any((args.metadata_csv, args.image_names, args.image_list)) or (
        args.start_index is not None or args.end_index is not None
    ):
        raise ValueError(
            '--input-image cannot be combined with --metadata-csv, --image-names, '
            '--image-list, --start-index, or --end-index'
        )
    direct_paths = [path.expanduser().resolve() for path in args.input_image]
    image_jobs = []
    used_names = set()
    for image_path in direct_paths:
        image_name = image_path.stem
        if image_name in used_names:
            raise ValueError(
                f'Duplicate input image stem {image_name!r}; please rename one of the images'
            )
        used_names.add(image_name)
        image_jobs.append((image_name, image_path))
else:
    if args.input_dir is None:
        raise ValueError('--input-dir is required unless --input-image is used')
    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise FileNotFoundError(f'Input directory does not exist: {input_dir}')

    metadata_csv = (args.metadata_csv or input_dir / 'metadata.csv').expanduser().resolve()
    if metadata_csv.is_file():
        records = load_metadata(metadata_csv)
        input_source_description = f'metadata CSV {metadata_csv}'
    elif args.metadata_csv is not None:
        # An explicitly requested metadata file should still fail loudly.
        raise FileNotFoundError(f'Metadata CSV does not exist: {metadata_csv}')
    else:
        scanned_paths = sorted(
            path.resolve()
            for path in input_dir.rglob('*')
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not scanned_paths:
            raise FileNotFoundError(
                f'No supported images found recursively under: {input_dir}'
            )
        records = {}
        for image_path in scanned_paths:
            image_name = image_path.stem
            if image_name in records:
                raise ValueError(
                    'Duplicate image stem found while scanning input directory: '
                    f'{image_name!r}. Rename one image or provide metadata.csv '
                    'with unique image names.'
                )
            records[image_name] = image_path
        input_source_description = f'scanned directory {input_dir}'
        print(
            f'No metadata.csv found; recursively discovered '
            f'{len(records)} supported image(s)'
        )
    using_name_selection = bool(args.image_names or args.image_list)
    using_index_selection = args.start_index is not None or args.end_index is not None
    if using_name_selection and using_index_selection:
        raise ValueError(
            '--start-index/--end-index cannot be combined with --image-names/--image-list'
        )

    if using_index_selection:
        all_names = list(records)
        start_index = 0 if args.start_index is None else args.start_index
        end_index = len(all_names) if args.end_index is None else args.end_index
        if not 0 <= start_index <= end_index <= len(all_names):
            raise ValueError(
                f'Index range must satisfy 0 <= start-index <= end-index <= {len(all_names)}'
            )
        selected_names = all_names[start_index:end_index]
        if not selected_names:
            raise ValueError(
                f'The selected CSV index range [{start_index}, {end_index}) is empty'
            )
        print(f'Selected CSV index range [{start_index}, {end_index})')
    else:
        selected_names = parse_selected_names(args, records)
    image_jobs = [(name, records[name]) for name in selected_names]

invalid_paths = [
    f'{name}: {path}'
    for name, path in image_jobs
    if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES
]
if invalid_paths:
    raise FileNotFoundError(f'Invalid or unsupported image paths: {invalid_paths}')

reference = None
if args.check_reference is not None:
    if len(image_jobs) != 1:
        raise ValueError('--check-reference requires exactly one image.')
    reference = json.loads(args.check_reference.expanduser().read_text(encoding='utf-8'))
    if reference['pipeline'] != '1024' or reference['seed'] != 42:
        raise ValueError('Expected an NVWA 1024 reference at seed 42.')
    if hashlib.sha256(image_jobs[0][1].read_bytes()).hexdigest() != reference['image_sha256']:
        raise ValueError('Image bytes differ from the reference. Use the supplied PNG directly.')

output_dir.mkdir(parents=True, exist_ok=True)
if args.input_image:
    print(f'Loaded {len(image_jobs)} directly specified input image(s)')
else:
    print(f'Loaded {len(records)} image record(s) from {input_source_description}')
print(f'GPU {args.gpu_id} will process {len(image_jobs)} explicitly selected images')
print(f'Outputs will be saved to {output_dir}')

# 1. Setup Environment Map
envmap = EnvMap(torch.tensor(
    cv2.cvtColor(cv2.imread(str(script_dir / 'assets/hdri/forest.exr'), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB),
    dtype=torch.float32, device='cuda'
))

# 2. Load Pipeline. Machine-specific weight paths live in one JSON file.
model_dir = (
    args.model_dir.expanduser().resolve()
    if args.model_dir is not None
    else (script_dir / 'pretrained/TRELLIS.2-4B').resolve()
)
weights_config = (
    args.weights_config.expanduser().resolve()
    if args.weights_config is not None
    else script_dir / 'configs/inference_weights.json'
)
if args.weights_config is None and not weights_config.exists():
    weights_config = script_dir / 'configs/inference_weights.example.json'
if not model_dir.is_dir():
    raise FileNotFoundError(
        f'Base model directory does not exist: {model_dir}. '
        'See README.md for the expected pretrained layout.'
    )
if not weights_config.is_file():
    raise FileNotFoundError(
        f'Inference weight config does not exist: {weights_config}. '
        'Check --weights-config or use the bundled default configuration.'
    )

with weights_config.open('r', encoding='utf-8') as file:
    weight_settings = json.load(file)
if args.weights_config is None and weights_config.name == 'inference_weights.example.json':
    # The UV decoder ships with TRELLIS.2 and follows --model-dir.
    weight_settings['full_paths']['uv_slat_decoder'] = str(
        model_dir / 'ckpts/tex_dec_next_dc_f16c32_fp16.safetensors'
    )


def resolve_weight_paths(values, required):
    missing = required.difference(values)
    if missing:
        raise ValueError(f"Missing entries in {weights_config}: {sorted(missing)}")
    resolved = {}
    for name in sorted(required):
        path = Path(values[name]).expanduser()
        if not path.is_absolute():
            path = weights_config.parent / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Missing weight for {name}: {path}')
        resolved[name] = str(path)
    return resolved


lora_paths = resolve_weight_paths(weight_settings.get('lora_paths', {}), {
    'sparse_structure_flow_model', 'shape_slat_flow_model_1024',
    'tex_slat_flow_model_1024', 'uv_slat_flow_model_1024',
})
full_paths = resolve_weight_paths(weight_settings.get('full_paths', {}), {
    'shape_slat_decoder', 'tex_slat_decoder', 'uv_slat_decoder',
})
pipeline_config_path = model_dir / args.pipeline_config
if not pipeline_config_path.is_file():
    raise FileNotFoundError(f'Pipeline config does not exist: {pipeline_config_path}')

pipeline = LoraTrellis2ImageTo3DPipeline.from_pretrained(
    str(model_dir),
    config_file=args.pipeline_config,
    lora_paths=lora_paths,
    full_paths=full_paths,
    inference_1024=True,
    auxiliary_dir=script_dir / 'pretrained',
)
pipeline.cuda()

# 3. Load Image & Run
for image_index, (image_name, image_path) in enumerate(image_jobs, start=1):
    print(f"========================[{image_index}/{len(image_jobs)}] Processing {image_name}: {image_path.name}========================")
    image = Image.open(image_path)

    meshes, uv_meshes = pipeline.run(image, pipeline_type="1024", seed=42)
    if reference is not None:
        image.close()
        check_reference_output(reference, meshes[0], uv_meshes[0], output_dir)
        continue
    mesh = meshes[0]    
    mesh.simplify(16777216) # nvdiffrast limit
    uv_mesh = uv_meshes[0]
    uv_mesh.simplify(16777216)
    # print(mesh)

    # 4. Render Video
    video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
    output_dir_id = output_dir / image_name
    output_dir_id.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_dir_id / f"{image_name}_video.mp4", video, fps=15)

    video = render_utils.make_pbr_vis_frames(render_utils.render_video(uv_mesh, envmap=envmap))
    imageio.mimsave(output_dir_id / f"{image_name}_uv_video.mp4", video, fps=15)

    # 5. Export to GLB
    # glb = o_voxel.postprocess.to_glb(
    glb = to_glb(
        vertices            =   mesh.vertices,
        faces               =   mesh.faces,
        attr_volume         =   mesh.attrs,
        coords              =   mesh.coords,
        attr_layout         =   mesh.layout,
        voxel_size          =   mesh.voxel_size,
        aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target   =   1000000,
        # texture_size        =   2048,
        remesh              =   True,
        remesh_band         =   1,
        remesh_project      =   0,
        verbose             =   True
    )
    glb.export(output_dir_id / f"{image_name}_sample.glb", extension_webp=True)

    # uv_glb = o_voxel.postprocess.to_glb(
    uv_glb = to_glb(
        vertices            =   uv_mesh.vertices,
        faces               =   uv_mesh.faces,
        attr_volume         =   uv_mesh.attrs,
        coords              =   uv_mesh.coords,
        attr_layout         =   uv_mesh.layout,
        voxel_size          =   uv_mesh.voxel_size,
        aabb                =   [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target   =   1000000,
        # texture_size        =   2048,
        remesh              =   True,
        remesh_band         =   1,
        remesh_project      =   0,
        verbose             =   True
    )   
    uv_glb.export(output_dir_id / f"{image_name}_uv.glb", extension_webp=True)

    image.close()
    del mesh, uv_mesh, meshes, uv_meshes, glb, uv_glb, video, image
    gc.collect()
    torch.cuda.empty_cache()
