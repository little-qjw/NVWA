import torch
import numpy as np
import smplx
import trimesh
import cv2
import pyrender
import os
import igl
import pymeshlab as ml
import pickle
from pathlib import Path
from scipy.spatial import cKDTree
from smplx.lbs import lbs, batch_rodrigues, vertices2joints, batch_rigid_transform

# --- 1. Configuration management ---
class ProjectConfig:
    def __init__(self, input_id, root_dir=None):
        self.input_id = input_id
        self.base_dir = Path(root_dir)
        project_root = Path(__file__).resolve().parents[2]
        self.model_path = project_root / "pretrained/SMPLX-Params/models"
        # self.input_folder = self.base_dir / "test_vae/GT"
        self.input_folder = project_root / "outputs"
        self.output_root = self.input_folder / "results" / f"{input_id}"

        # Predefined subdirectories.
        self.mesh_dir = self.output_root / "mesh"
        self.obj_dir = self.output_root / "obj"
        self.video_dir = self.output_root / "video"
        for d in [self.mesh_dir, self.obj_dir, self.video_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.amass_path = self.base_dir / "SFU/SFU/0017/0017_SpeedVault001_stageii.npz"
        self.smplx_neutral_path = self.model_path / "smplx/SMPLX_NEUTRAL.npz"

# --- 2. Core mathematics and transformation engine ---
class SMPLXEngine:
    """Handle all SMPL-X coordinate transformations and LBS operations."""
    def __init__(self, config, device='cuda'):
        self.device = torch.device(device)
        self.config = config
        self.model = smplx.create(
            model_path=str(config.model_path),
            model_type='smplx',
            gender='neutral',
            use_pca=False
        ).to(self.device)
        
        smplx_data = np.load(config.smplx_neutral_path, allow_pickle=True)
        self.smplx_weights = torch.from_numpy(smplx_data['weights']).float().to(self.device)

    def to_tensor(self, data):
        if torch.is_tensor(data):
            return data.to(device=self.device, dtype=torch.float32)
        if isinstance(data, (np.ndarray, list, tuple, int, float, np.number)):
            return torch.as_tensor(
                data, dtype=torch.float32, device=self.device
            )
        raise TypeError(
            f"Expected a numeric pose value, got {type(data).__name__}"
        )

    def compute_lbs_matrices(self, full_pose, betas=None):
        """Compute generic LBS matrices."""
        # Compute joint positions J.
        v_template = self.model.v_template.unsqueeze(0)
        if betas is not None:
            v_shaped = v_template + smplx.lbs.blend_shapes(betas[:, :10], self.model.shapedirs)
        else:
            v_shaped = v_template
        
        J = vertices2joints(self.model.J_regressor, v_shaped)
        rot_mats = batch_rodrigues(full_pose.view(-1, 3)).view(1, -1, 3, 3)
        _, A = batch_rigid_transform(rot_mats, J, self.model.parents)
        return A, J

    def shaped_smplx_vertices(self, betas=None):
        """Return SMPL-X T-pose vertices with the specified shape parameters."""
        v_template = self.model.v_template.unsqueeze(0)
        if betas is not None:
            return v_template + smplx.lbs.blend_shapes(betas[:, :10], self.model.shapedirs)
        return v_template

    def posed_smplx_vertices(self, full_pose, betas=None):
        """Return SMPL-X vertices for the given pose and betas."""
        v_shaped = self.shaped_smplx_vertices(betas)
        A, _ = self.compute_lbs_matrices(full_pose, betas)
        return self.apply_lbs(v_shaped[0], self.smplx_weights, A)

    def apply_lbs(self, v_rest, weights, A, inverse=False):
        """Apply forward or inverse LBS."""
        T = torch.matmul(weights.unsqueeze(0), A.view(1, 55, 16)).view(1, -1, 4, 4)
        if inverse:
            T = torch.linalg.pinv(T)
            
        v_homo = torch.cat([v_rest, torch.ones(v_rest.shape[0], 1, device=self.device)], dim=-1)
        v_out = torch.matmul(T[0], v_homo.unsqueeze(-1))[:, :3, 0]
        return v_out

    def get_full_pose(self, params, use_hands=False):
        """Extract the complete pose from a parameter dictionary."""
        # v9/v10 outputs include strings, optimizer history, masks and other
        # metadata. Convert only the numerical SMPL-X reconstruction fields.
        required = (
            'global_orient',
            'body_pose',
            'jaw_pose',
            'leye_pose',
            'reye_pose',
        )
        optional = (
            'left_hand_pose',
            'right_hand_pose',
            'betas',
            'scale',
            'transl',
        )
        missing = [key for key in required if key not in params]
        if missing:
            raise KeyError(
                "optimized_params.pkl is missing required SMPL-X fields: "
                + ", ".join(missing)
            )
        p = {
            key: self.to_tensor(params[key])
            for key in required + optional
            if key in params
        }
        hand_pose = torch.zeros((1, 90), device=self.device) if not use_hands else \
                    torch.cat([p['left_hand_pose'], p['right_hand_pose']], dim=1)
        
        full_pose = torch.cat([
            p['global_orient'], p['body_pose'], p['jaw_pose'], 
            p['leye_pose'], p['reye_pose'], hand_pose
        ], dim=1).reshape(1, 55, 3)
        return full_pose, p.get('betas'), p.get('scale', 1.0), p.get('transl', 0.0)

# --- 3. Geometry repair utilities ---
class MeshRepair:
    @staticmethod
    def align_vertex_colors(vertex_colors, num_vertices):
        if vertex_colors is None:
            return None

        vertex_colors = np.asarray(vertex_colors)
        if vertex_colors.shape[0] == num_vertices:
            return vertex_colors

        if vertex_colors.shape[0] > num_vertices:
            print(f"[Warning] vertex colors longer than vertices: {vertex_colors.shape[0]} -> {num_vertices}")
            return vertex_colors[:num_vertices]

        print(f"[Warning] vertex colors shorter than vertices: {vertex_colors.shape[0]} -> {num_vertices}, padding colors")
        if vertex_colors.shape[0] == 0:
            fill_color = np.array([200, 200, 200, 255], dtype=np.uint8)
            if vertex_colors.ndim == 2 and vertex_colors.shape[1] != 4:
                fill_color = np.full((vertex_colors.shape[1],), 200, dtype=np.uint8)
        else:
            fill_color = np.median(vertex_colors, axis=0).astype(vertex_colors.dtype)

        pad = np.repeat(fill_color[None, :], num_vertices - vertex_colors.shape[0], axis=0)
        return np.concatenate([vertex_colors, pad], axis=0)

    @staticmethod
    def remove_distorted_faces(v, f, vertex_colors=None, threshold=3.0):
        """Identify and remove severely stretched faces."""
        vertex_colors = MeshRepair.align_vertex_colors(vertex_colors, v.shape[0])
        l = igl.edge_lengths(v, f)
        avg_l = np.mean(l)
        bad_faces = np.any(l > avg_l * threshold, axis=1)
        bad_vids = np.unique(f[bad_faces])
        face_mask = ~np.any(np.isin(f, bad_vids), axis=1)

        kept_faces = f[face_mask]
        kept_vids, inverse = np.unique(kept_faces.reshape(-1), return_inverse=True)
        new_vertices = v[kept_vids]
        new_faces = inverse.reshape((-1, 3))
        new_colors = vertex_colors[kept_vids] if vertex_colors is not None else None

        mesh = trimesh.Trimesh(
            vertices=new_vertices,
            faces=new_faces,
            vertex_colors=new_colors,
            process=False,
        )
        return mesh

    @staticmethod
    def read_obj_with_vertex_colors(obj_path):
        vertices = []
        colors = []
        faces = []

        with open(obj_path, "r") as f:
            for line in f:
                if line.startswith("v "):
                    parts = line.strip().split()
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    if len(parts) >= 7:
                        rgb = [float(parts[4]), float(parts[5]), float(parts[6])]
                        if max(rgb) <= 1.0:
                            rgb = [c * 255.0 for c in rgb]
                        colors.append([*rgb, 255.0])
                    else:
                        colors.append([200.0, 200.0, 200.0, 255.0])
                elif line.startswith("f "):
                    ids = [int(part.split("/")[0]) - 1 for part in line.strip().split()[1:]]
                    for i in range(1, len(ids) - 1):
                        faces.append([ids[0], ids[i], ids[i + 1]])

        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        colors = np.clip(np.asarray(colors), 0, 255).astype(np.uint8)
        return vertices, faces, colors

    @staticmethod
    def poisson_reconstruct(input_path, output_path, depth=10):
        """Run Poisson reconstruction through MeshLab."""
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(str(input_path))
        ms.compute_normal_per_face()
        ms.generate_surface_reconstruction_screened_poisson(depth=depth, scale=1.1, preclean=True)
        ms.save_current_mesh(str(output_path))

    @staticmethod
    def transfer_attributes(source_vertices, source_values, target_vertices):
        """
        Transfer generic attributes such as colors and weights.
        source_vertices: (N, 3) source vertex coordinates
        source_values: (N, D) source attributes (D=4 for color, D=55 for weights)
        target_vertices: (M, 3) target mesh vertex coordinates
        """
        from scipy.spatial import cKDTree
        tree = cKDTree(source_vertices)
        _, indices = tree.query(target_vertices)
        return source_values[indices]

    @staticmethod
    def remove_internal_topology(mesh_path, alpha=0.2, offset=0.01):
        """Remove internal topology while retaining the visible outer surface."""
        ms = ml.MeshSet()
        ms.load_new_mesh(str(mesh_path))
        ms.generate_alpha_wrap(alpha=ml.PercentageValue(alpha), offset=ml.PercentageValue(offset))
        return ms

# --- 4. Weight binder ---
class WeightBinder:
    def __init__(self, engine):
        self.engine = engine

    def bind(self, source_v, source_f, source_weights, target_v, target_f):
        """Transfer weights from the source mesh to the target mesh."""
        # Wrap the existing closest-surface matching and inpainting/smoothing logic.
        # This simplified implementation delegates to functions in src.utils.
        from src.utils import find_matches_closest_surface, inpaint, smooth
        
        # Compute normals.
        n1 = igl.per_vertex_normals(source_v, source_f)
        n2 = igl.per_vertex_normals(target_v, target_f)
        
        diag = igl.bounding_box_diagonal(target_v)
        dist_thresh = (0.05 * diag) ** 2
        
        matched, weights_interp = find_matches_closest_surface(
            source_v, source_f, n1, target_v, target_f, n2, 
            source_weights, dist_thresh, 35
        )
        
        inpainted, _ = inpaint(target_v, target_f, weights_interp, matched)
        smoothed, _ = smooth(target_v, target_f, inpainted, matched, 0.05*diag)
        
        return smoothed / (smoothed.sum(axis=1, keepdims=True) + 1e-8)

class MotionRenderer:
    def __init__(self, width=800, height=800):
        self.W, self.H = width, height
        self.scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0], ambient_light=[0.1, 0.1, 0.1])
        self.camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        self.camera_node = self.scene.add(self.camera)
        self.light = self.scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=5.0))
        self.renderer = pyrender.OffscreenRenderer(self.W, self.H)

    def look_at(self, eye, target):
        z = (eye - target) / np.linalg.norm(eye - target)
        x = np.cross(np.array([0, 0, 1]), z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, eye
        return m

    def render_frame(self, vertices, faces):
        mesh_trimesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        material = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.7, 0.7, 0.9, 1.0], metallicFactor=0.2, roughnessFactor=0.5)
        mesh_render = pyrender.Mesh.from_trimesh(mesh_trimesh, material=material)
        
        mesh_node = self.scene.add(mesh_render)
        
        # Camera tracking logic.
        center = vertices.mean(axis=0)
        eye = center + np.array([2.5, 0.0, 0.6])
        cam_pose = self.look_at(eye, center)
        self.scene.set_pose(self.camera_node, cam_pose)
        self.scene.set_pose(self.light, cam_pose)

        color, _ = self.renderer.render(self.scene)
        self.scene.remove_node(mesh_node)
        return cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    
# --- 5. Main pipeline ---
def run_animation_pipeline(input_id):
    cfg = ProjectConfig(input_id)
    engine = SMPLXEngine(cfg)
    repair = MeshRepair()
    binder = WeightBinder(engine)
    
    # 1. Load the initial SMPL-X parameters.
    params_path = cfg.input_folder / "smplx_v11" / f"{cfg.input_id}" / "optimized_params.pkl"  # SMPL-X parameters.
    with open(params_path, "rb") as f:
        raw_params = pickle.load(f)

    # 2. Bind the initial weights.
    print("-> Binding initial weights...")
    source_mesh_path = cfg.input_folder / "smplx_v11" / f"{cfg.input_id}" / "optimized_smplx.obj"  # SMPL-X mesh.
    target_mesh_path = cfg.input_folder / "color_obj" / f"{cfg.input_id}.obj"
    V1, F1 = igl.read_triangle_mesh(str(source_mesh_path))
    V2, F2, vertex_colors = repair.read_obj_with_vertex_colors(target_mesh_path)
    weight = binder.bind(V1, F1, engine.smplx_weights.cpu().numpy(), V2, F2)
    w_obs = engine.to_tensor(weight)
    v_obs = engine.to_tensor(V2)
    f_obs = F2
    
    # Load a weight file directly.
    # weight_data = np.load(cfg.input_folder / "weights" / f"rigged_data_{input_id}.npz")
    # v_obs = engine.to_tensor(weight_data['V'])
    # w_obs = engine.to_tensor(weight_data['weights'])
    # f_obs = weight_data['f']

    # 3. Restore the T-pose.
    full_pose, betas, scale, transl = engine.get_full_pose(raw_params)
    # Compute the observed-pose LBS matrices A_curr and T-pose joints J_t.
    A_curr, J_t = engine.compute_lbs_matrices(full_pose, betas)

    smplx_tpose_vertices = engine.shaped_smplx_vertices(betas)[0].detach().cpu().numpy()
    smplx_tpose_path = cfg.mesh_dir / "smplx_tpose.obj"
    trimesh.Trimesh(
        vertices=smplx_tpose_vertices,
        faces=engine.model.faces,
        process=False,
    ).export(smplx_tpose_path)
    print(f"-> SMPL-X T-pose saved to {smplx_tpose_path}")

    smplx_xpose_vertices = engine.posed_smplx_vertices(full_pose, betas).detach().cpu().numpy()
    smplx_xpose_path = cfg.mesh_dir / "smplx_xpose.obj"
    trimesh.Trimesh(
        vertices=smplx_xpose_vertices,
        faces=engine.model.faces,
        process=False,
    ).export(smplx_xpose_path)
    print(f"-> SMPL-X original pose saved to {smplx_xpose_path}")
    
    # Restore vertices to T-pose space.
    v_centered = (v_obs / (scale + 1e-8)) - transl  # Align with the canonical SMPL-X template.
    trimesh.Trimesh(v_centered.cpu().numpy(), f_obs, vertex_colors=vertex_colors, process=False).export(cfg.mesh_dir / "xpose.obj")
    print(f"-> Initial pose saved to {cfg.mesh_dir / 'xpose.obj'}")
    v_tpose = engine.apply_lbs(v_centered, w_obs, A_curr, inverse=True)
    T_pose_path = cfg.mesh_dir / "tpose.obj"
    trimesh.Trimesh(v_tpose.detach().cpu().numpy(), f_obs, vertex_colors=vertex_colors, process=False).export(T_pose_path)
    print(f"-> T-pose saved to {T_pose_path}")

    # Remove T-pose faces with abnormally stretched long edges.
    tpose_clean_mesh = repair.remove_distorted_faces(
        v_tpose.detach().cpu().numpy(),
        f_obs,
        vertex_colors=vertex_colors,
        threshold=3.0,
    )
    tpose_clean_path = cfg.mesh_dir / "tpose_clean.obj"
    tpose_clean_mesh.export(tpose_clean_path)
    print(f"-> Clean T-pose saved to {tpose_clean_path}")

    # 4. Drive the mesh to A-pose.
    a_body_pose = torch.zeros((1, 63), device=engine.device)
    a_body_pose[0, 15*3 + 2] = -0.6  # Left shoulder (15), near 90 degrees (1.57 radians).
    a_body_pose[0, 16*3 + 2] = 0.6  # Right shoulder (16), near 90 degrees (1.57 radians).
    a_body_pose[0, 0*3 + 2] = 0.4  # Rotate the left leg inward.
    a_body_pose[0, 1*3 + 2] = -0.4  # Rotate the right leg inward.
    # Construct the complete 55-joint pose vector.
    full_apose = torch.zeros((1, 55, 3), device=engine.device)
    full_apose[0, 1:22] = a_body_pose.view(21, 3)

    A_apose, _ = engine.compute_lbs_matrices(full_apose, betas)

    smplx_apose_vertices = engine.posed_smplx_vertices(full_apose, betas).detach().cpu().numpy()
    smplx_apose_path = cfg.mesh_dir / "smplx_apose.obj"
    trimesh.Trimesh(
        vertices=smplx_apose_vertices,
        faces=engine.model.faces,
        process=False,
    ).export(smplx_apose_path)
    print(f"-> SMPL-X A-pose saved to {smplx_apose_path}")

    v_apose = engine.apply_lbs(v_tpose, w_obs, A_apose)

    apose_path = cfg.mesh_dir / "apose.obj"
    trimesh.Trimesh(v_apose.detach().cpu().numpy(), f_obs, vertex_colors=vertex_colors, process=False).export(apose_path)
    print(f"-> A-pose saved to {apose_path}")

    # Remove A-pose faces with abnormally stretched long edges.
    apose_clean_mesh = repair.remove_distorted_faces(
        v_apose.detach().cpu().numpy(),
        f_obs,
        vertex_colors=vertex_colors,
        threshold=3.0,
    )
    apose_clean_path = cfg.mesh_dir / "apose_clean.obj"
    apose_clean_mesh.export(apose_clean_path)
    print(f"-> Clean A-pose saved to {apose_clean_path}")


if __name__ == "__main__":
    run_animation_pipeline("000004")
