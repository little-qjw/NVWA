import os
import numpy as np
import torch
import trimesh
import pickle
import argparse
from tqdm import tqdm
from scipy.spatial import cKDTree
import pdb
from pathlib import Path

# Import SMPL-X
try:
    import smplx
except ImportError:
    print("Error: smplx library not found. Install with: pip install smplx")
    exit(1)


class VPoser:
    """VPoser wrapper for loading and using the pose prior"""
    def __init__(self, vposer_path, device='cuda'):
        """
        Initialize VPoser model.

        Args:
            vposer_path: Path to VPoser model directory (should contain snapshots/V02_05/)
            device: 'cuda' or 'cpu'
        """
        self.device = device

        # Construct path to VPoser model
        model_path = vposer_path

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"VPoser model not found at {model_path}. "
                f"Please ensure VPoser v2.0 is downloaded and the path is correct."
            )

        # Import human_body_prior
        try:
            from human_body_prior.tools.model_loader import load_model
            from human_body_prior.models.vposer_model import VPoser as VPoserModel
        except ImportError:
            raise ImportError(
                "human_body_prior library not found. "
                "Run bash setup.sh --basic from the NVWA repository root."
            )

        # Load VPoser model
        print(f"Loading VPoser from {model_path}...")
        self.vposer_model, _ = load_model(
            model_path,
            model_code=VPoserModel,
            remove_words_in_model_weights='vp_model.',
            disable_grad=False
        )
        self.vposer_model = self.vposer_model.to(device)
        self.vposer_model.eval()  # Set to evaluation mode

        print(f"VPoser v2.0 loaded successfully!")

    def encode(self, pose):
        """
        Encode body pose to latent code.

        Args:
            pose: (batch_size, 63) body pose in axis-angle format

        Returns:
            latent_code: (batch_size, 32) latent representation (mean of posterior)
        """
        q_z = self.vposer_model.encode(pose)
        return q_z.mean

    def decode(self, latent_code):
        """
        Decode latent code to body pose.

        Args:
            latent_code: (batch_size, 32) latent representation

        Returns:
            pose: (batch_size, 63) reconstructed body pose in axis-angle format
        """
        decode_results = self.vposer_model.decode(latent_code)
        pose_body = decode_results['pose_body']  # Shape: (batch_size, 21, 3)
        return pose_body.reshape(pose_body.shape[0], -1)  # Reshape to (batch_size, 63)


def load_mesh_with_uv_colors(obj_path):
    """
    Load mesh with UV coordinates stored as vertex colors.

    Args:
        obj_path: Path to OBJ file with vertex colors (u, v, 1)

    Returns:
        vertices: (N, 3) array of vertex positions
        faces: (F, 3) array of face indices
        uv_coords: (N, 2) array of UV coordinates
    """
    vertices = []
    uv_coords = []
    faces = []

    with open(obj_path, 'r') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.strip().split()
                # Format: v x y z r g b
                # where r=u, g=v, b=1
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(parts) >= 7:
                    uv_coords.append([float(parts[4]), float(parts[5])])
                else:
                    uv_coords.append([0.0, 0.0])
            elif line.startswith('f '):
                parts = line.strip().split()[1:]
                face = []
                for part in parts:
                    # Handle different face formats
                    v_idx = int(part.split('/')[0]) - 1
                    face.append(v_idx)
                faces.append(face)

    vertices = np.array(vertices)
    uv_coords = np.array(uv_coords)
    faces = np.array(faces)

    print(f"Loaded mesh: {len(vertices)} vertices, {len(faces)} faces")

    return vertices, faces, uv_coords


def load_smplx_uv(smplx_uv_path):
    """
    Load SMPL-X UV coordinates from OBJ file.

    Args:
        smplx_uv_path: Path to smplx_uv.obj

    Returns:
        uv_coords: (N, 2) array of UV coordinates for SMPL-X vertices
    """
    vertices = []
    uv_coords_raw = []
    vertex_to_uv = {}

    with open(smplx_uv_path, 'r') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.strip().split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('vt '):
                parts = line.strip().split()
                uv_coords_raw.append([float(parts[1]), float(parts[2])])
            elif line.startswith('f '):
                parts = line.strip().split()[1:]
                for part in parts:
                    splits = part.split('/')
                    v_idx = int(splits[0]) - 1
                    if len(splits) >= 2 and splits[1]:
                        uv_idx = int(splits[1]) - 1
                        if v_idx not in vertex_to_uv:
                            vertex_to_uv[v_idx] = uv_idx

    vertices = np.array(vertices)
    uv_coords_raw = np.array(uv_coords_raw)

    num_vertices = len(vertices)
    uv_coords = np.zeros((num_vertices, 2))
    for v_idx in range(num_vertices):
        if v_idx in vertex_to_uv:
            uv_coords[v_idx] = uv_coords_raw[vertex_to_uv[v_idx]]

    return uv_coords


def find_correspondence_uv(human_uv, smplx_uv):
    """
    Find correspondence between human vertices and SMPL-X vertices using UV space.

    Args:
        human_uv: (M, 2) UV coordinates of human mesh vertices
        smplx_uv: (N, 2) UV coordinates of SMPL-X vertices

    Returns:
        indices: (M,) array of SMPL-X vertex indices for each human vertex
    """
    tree = cKDTree(smplx_uv)
    _, indices = tree.query(human_uv)
    return indices


def identify_critical_regions(human_uv, device='cuda'):
    """
    Identify vertices belonging to critical regions (face, hands, feet) based on UV coordinates.
    These regions should never be treated as outliers.

    Note: UV V-coordinate is flipped (v -> 1-v) to match the actual UV layout.

    Args:
        human_uv: (N, 2) numpy array of UV coordinates
        device: torch device

    Returns:
        face_mask: (N,) boolean tensor indicating face vertices
        hands_feet_mask: (N,) boolean tensor indicating hand/feet vertices
        critical_mask: (N,) boolean tensor indicating all critical vertices (face + hands + feet)
    """
    # UV bounding boxes (these are already in the correct coordinate system after flipping)
    # Face: (u0, v0, u1, v1)
    face_bbox = (0.1787, 0.1533, 0.4277, 0.3379)
    # Hands and Feet: (u0, v0, u1, v1)
    hands_feet_bbox = (0.6260, 0.7471, 1.0, 1.0)

    # Convert to torch tensors and flip V coordinate
    human_uv_torch = torch.tensor(human_uv, dtype=torch.float32, device=device)
    human_uv_flipped = human_uv_torch.clone()
    human_uv_flipped[:, 1] = 1 - human_uv_torch[:, 1]  # Flip V: v -> 1-v

    # Identify face vertices using flipped UV coordinates
    face_mask = (
        (human_uv_flipped[:, 0] >= face_bbox[0]) &
        (human_uv_flipped[:, 0] <= face_bbox[2]) &
        (human_uv_flipped[:, 1] >= face_bbox[1]) &
        (human_uv_flipped[:, 1] <= face_bbox[3])
    )

    # Identify hands and feet vertices using flipped UV coordinates
    hands_feet_mask = (
        (human_uv_flipped[:, 0] >= hands_feet_bbox[0]) &
        (human_uv_flipped[:, 0] <= hands_feet_bbox[2]) &
        (human_uv_flipped[:, 1] >= hands_feet_bbox[1]) &
        (human_uv_flipped[:, 1] <= hands_feet_bbox[3])
    )

    # Combined critical mask
    # critical_mask = face_mask | hands_feet_mask
    num_vertices = len(human_uv)
    critical_mask = torch.zeros(num_vertices, dtype=torch.bool, device=device)

    return face_mask, hands_feet_mask, critical_mask


def initialize_smplx_params(device='cuda'):
    """
    Initialize SMPL-X parameters (T-pose with all zeros).
    Parameters are grouped as:
    - Group A: global_orient, transl, scale (global positioning and scaling)
    - Group B: betas (body shape)
    - Group C: body_pose, left_hand_pose, right_hand_pose (body poses)
    - Group D: jaw_pose, leye_pose, reye_pose, expression (facial poses - FIXED)

    Returns:
        params: Dictionary of parameters
    """
    params = {
        # Group A: Global positioning and scaling (optimized)
        'global_orient': torch.zeros(1, 3, device=device, requires_grad=True),
        'transl': torch.zeros(1, 3, device=device, requires_grad=True),
        'scale': torch.ones(1, 1, device=device, requires_grad=True),  # NEW: Global scale parameter

        # Group B: Body shape (optimized with regularization)
        'betas': torch.zeros(1, 10, device=device, requires_grad=True),

        # Group C: Body poses (optimized with VPoser regularization)
        'body_pose': torch.zeros(1, 63, device=device, requires_grad=True),
        'left_hand_pose': torch.zeros(1, 45, device=device, requires_grad=True),
        'right_hand_pose': torch.zeros(1, 45, device=device, requires_grad=True),

        # Group D: Facial poses (FIXED - not optimized)
        'jaw_pose': torch.zeros(1, 3, device=device, requires_grad=False),
        'leye_pose': torch.zeros(1, 3, device=device, requires_grad=False),
        'reye_pose': torch.zeros(1, 3, device=device, requires_grad=False),
        'expression': torch.zeros(1, 10, device=device, requires_grad=False),
    }
    return params


def optimize_smplx(human_mesh_path, smplx_model_dir, smplx_uv_path,
                   output_dir, vposer_path=None, lr=1e-3, iterations=1000,
                   device='cuda', gender='neutral',
                   lambda_betas=1e-3, lambda_vposer=1e-2, lambda_scale=1e-3,
                   enable_robust_fitting=False,
                   outlier_percentile=90,
                   outlier_update_interval=1000,
                   lambda_betas_init=1e-2,
                   lambda_betas_final=1e-3,
                   lambda_vposer_init=1e-1,
                   lambda_vposer_final=1e-2,
                   face_loss_weight=5.0):
    """
    Optimize SMPL-X parameters to fit a human mesh with regularization.

    Args:
        human_mesh_path: Path to human mesh with UV vertex colors
        smplx_model_dir: Directory containing SMPL-X model files
        smplx_uv_path: Path to smplx_uv.obj
        output_dir: Directory to save results
        vposer_path: Path to VPoser model directory (optional, enables pose prior)
        lr: Learning rate
        iterations: Number of optimization iterations
        device: 'cuda' or 'cpu'
        gender: 'neutral', 'male', or 'female'
        lambda_betas: Weight for beta regularization (used when robust fitting is disabled)
        lambda_vposer: Weight for VPoser regularization (used when robust fitting is disabled)
        lambda_scale: Weight for scale regularization (encourages scale close to 1.0)
        enable_robust_fitting: Enable progressive robust optimization with outlier masking
        outlier_percentile: Percentile threshold for outlier detection (e.g., 90 = top 10% are outliers)
        outlier_update_interval: Update outlier mask every N iterations
        lambda_betas_init: Initial beta regularization weight (when robust fitting is enabled)
        lambda_betas_final: Final beta regularization weight (when robust fitting is enabled)
        lambda_vposer_init: Initial VPoser regularization weight (when robust fitting is enabled)
        lambda_vposer_final: Final VPoser regularization weight (when robust fitting is enabled)
        face_loss_weight: Weight multiplier for face vertices (higher = better face alignment)
    """
    # Check device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'

    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load VPoser if path provided
    vposer = None
    if vposer_path is not None:
        print("\n" + "="*60)
        print("Loading VPoser pose prior...")
        print("="*60)
        try:
            vposer = VPoser(vposer_path, device=device)
        except Exception as e:
            print(f"Warning: Failed to load VPoser: {e}")
            print("Continuing without VPoser regularization...")
            vposer = None

    # Load human mesh with UV colors
    print("\n" + "="*60)
    print("Loading input data...")
    print("="*60)
    human_vertices, human_faces, human_uv = load_mesh_with_uv_colors(human_mesh_path)

    # Load SMPL-X UV coordinates
    smplx_uv = load_smplx_uv(smplx_uv_path)
    print(f"Loaded {len(smplx_uv)} SMPL-X UV coordinates")

    # Identify critical regions (face, hands, feet)
    print("\nIdentifying critical regions (face, hands, feet)...")
    face_mask, hands_feet_mask, critical_mask = identify_critical_regions(human_uv, device)
    num_face = face_mask.sum().item()
    num_hands_feet = hands_feet_mask.sum().item()
    num_critical = critical_mask.sum().item()
    print(f"  Face vertices: {num_face} ({100*num_face/len(human_uv):.1f}%)")
    print(f"  Hands/Feet vertices: {num_hands_feet} ({100*num_hands_feet/len(human_uv):.1f}%)")
    print(f"  Total critical vertices: {num_critical} ({100*num_critical/len(human_uv):.1f}%)")
    print(f"  These vertices will:")
    print(f"    - Always be inliers (never masked as outliers)")
    print(f"    - Have {face_loss_weight}x weight for face alignment")

    # Find correspondence
    print("\nFinding correspondence in UV space...")
    correspondence = find_correspondence_uv(human_uv, smplx_uv)
    print(f"Correspondence found for {len(correspondence)} vertices")

    # Convert to torch tensors
    human_vertices_torch = torch.tensor(human_vertices, dtype=torch.float32, device=device)
    correspondence_torch = torch.tensor(correspondence, dtype=torch.long, device=device)

    # Initialize SMPL-X model
    print(f"\nInitializing SMPL-X model (gender: {gender})...")
    smplx_model = smplx.create(
        model_path=smplx_model_dir,
        model_type='smplx',
        gender=gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz',
        use_pca=False
    ).to(device)

    # Initialize parameters
    params = initialize_smplx_params(device)

    # Setup optimizer (only optimize parameters with requires_grad=True)
    # This automatically excludes Group D (facial poses)
    param_list = [params[key] for key in params.keys() if params[key].requires_grad]
    optimizer = torch.optim.Adam(param_list, lr=lr)

    # Initialize outlier mask (all points are inliers initially)
    inlier_mask = torch.ones(len(human_vertices_torch), dtype=torch.bool, device=device)

    # Create per-vertex loss weights (face vertices get higher weight)
    vertex_weights = torch.ones(len(human_vertices_torch), dtype=torch.float32, device=device)
    vertex_weights[face_mask] = face_loss_weight

    # Print optimization settings
    print("\n" + "="*60)
    print("OPTIMIZATION CONFIGURATION")
    print("="*60)
    print(f"Learning rate: {lr}")
    print(f"Iterations: {iterations}")
    print(f"Face alignment weight: {face_loss_weight}x (face vertices weighted {face_loss_weight}x more)")

    if enable_robust_fitting:
        print(f"\n🔧 ROBUST FITTING ENABLED:")
        print(f"  Strategy: Progressive outlier masking + regularization decay")
        print(f"  Outlier detection threshold: {outlier_percentile}th percentile ({100-outlier_percentile}% outliers)")
        print(f"  Outlier mask update interval: every {outlier_update_interval} iterations")
        print(f"  Critical regions protection: Face, hands, and feet NEVER marked as outliers")
        print(f"  Regularization schedule:")
        print(f"    Beta:   {lambda_betas_init:.0e} → {lambda_betas_final:.0e}")
        print(f"    VPoser: {lambda_vposer_init:.0e} → {lambda_vposer_final:.0e}" if vposer else "    VPoser: DISABLED")
        print(f"    Scale:  {lambda_scale:.0e} (constant)")
    else:
        print(f"\nRegularization weights (fixed):")
        print(f"  Beta regularization: {lambda_betas}")
        print(f"  VPoser regularization: {lambda_vposer}" if vposer else "  VPoser regularization: DISABLED")
        print(f"  Scale regularization: {lambda_scale}")

    print(f"\nParameter groups:")
    print(f"  Group A (Global positioning + scale): global_orient, transl, scale")
    print(f"    → Status: OPTIMIZED (scale regularized to stay near 1.0)")
    print(f"  Group B (Body shape): betas")
    print(f"    → Status: OPTIMIZED with L2 regularization")
    print(f"  Group C (Body poses): body_pose, left_hand_pose, right_hand_pose")
    print(f"    → Status: OPTIMIZED" + (" with VPoser regularization" if vposer else ""))
    print(f"  Group D (Facial poses): jaw_pose, leye_pose, reye_pose, expression")
    print(f"    → Status: FIXED (not optimized to prevent overfitting)")
    print("="*60 + "\n")

    # Optimization loop
    print("Starting optimization...\n")

    pbar = tqdm(range(iterations))
    for i in pbar:
        # Update outlier mask periodically
        if enable_robust_fitting and i > 0 and i % outlier_update_interval == 0:
            with torch.no_grad():
                # Compute current SMPL-X fit
                output = smplx_model(
                    global_orient=params['global_orient'],
                    transl=params['transl'],
                    betas=params['betas'],
                    body_pose=params['body_pose'],
                    left_hand_pose=params['left_hand_pose'],
                    right_hand_pose=params['right_hand_pose'],
                    jaw_pose=params['jaw_pose'],
                    leye_pose=params['leye_pose'],
                    reye_pose=params['reye_pose'],
                    expression=params['expression'],
                    return_verts=True
                )

                smplx_vertices = output.vertices[0]
                # Apply scale
                smplx_vertices_scaled = smplx_vertices * params['scale']
                smplx_corresponding = smplx_vertices_scaled[correspondence_torch]

                # Compute per-vertex squared distances
                per_vertex_errors = torch.sum((human_vertices_torch - smplx_corresponding) ** 2, dim=1)

                # Only consider non-critical vertices for outlier detection
                non_critical_mask = ~critical_mask
                non_critical_errors = per_vertex_errors[non_critical_mask]

                if len(non_critical_errors) > 0:
                    # Find threshold using percentile on non-critical vertices only
                    threshold = torch.quantile(non_critical_errors, outlier_percentile / 100.0)

                    # Update mask: True = inlier (keep), False = outlier (discard)
                    # Critical vertices are ALWAYS inliers
                    inlier_mask = critical_mask | (per_vertex_errors <= threshold)
                else:
                    # If no non-critical vertices, all are inliers
                    inlier_mask = torch.ones_like(per_vertex_errors, dtype=torch.bool)

                num_inliers = inlier_mask.sum().item()
                num_outliers = len(inlier_mask) - num_inliers
                outlier_percentage = 100 * num_outliers / len(inlier_mask)
                num_critical_inliers = (inlier_mask & critical_mask).sum().item()

                print(f"\n[Iteration {i}] Outlier mask updated:")
                print(f"  Inliers: {num_inliers} ({100-outlier_percentage:.1f}%)")
                print(f"    - Critical (face/hands/feet): {num_critical_inliers}")
                print(f"    - Non-critical body: {num_inliers - num_critical_inliers}")
                print(f"  Outliers: {num_outliers} ({outlier_percentage:.1f}%) - likely clothing/hair")
                print(f"  Error threshold: {threshold.item():.6f}")
                print(f"  Current scale: {params['scale'].item():.4f}")

        # Progressive regularization weight decay
        if enable_robust_fitting:
            # Linear interpolation from initial to final weights
            progress = min(i / iterations, 1.0)
            current_lambda_betas = lambda_betas_init + progress * (lambda_betas_final - lambda_betas_init)
            current_lambda_vposer = lambda_vposer_init + progress * (lambda_vposer_final - lambda_vposer_init)
        else:
            current_lambda_betas = lambda_betas
            current_lambda_vposer = lambda_vposer

        optimizer.zero_grad()

        # Forward pass through SMPL-X
        output = smplx_model(
            global_orient=params['global_orient'],
            transl=params['transl'],
            betas=params['betas'],
            body_pose=params['body_pose'],
            left_hand_pose=params['left_hand_pose'],
            right_hand_pose=params['right_hand_pose'],
            jaw_pose=params['jaw_pose'],
            leye_pose=params['leye_pose'],
            reye_pose=params['reye_pose'],
            expression=params['expression'],
            return_verts=True
        )

        smplx_vertices = output.vertices[0]  # (10475, 3)

        # Apply scale to SMPL-X vertices
        smplx_vertices_scaled = smplx_vertices * params['scale']

        # Get corresponding SMPL-X vertices
        smplx_corresponding = smplx_vertices_scaled[correspondence_torch]

        # Data loss with optional masking and weighted vertices
        per_vertex_loss = torch.sum((human_vertices_torch - smplx_corresponding) ** 2, dim=1)

        # Apply vertex weights (face vertices weighted higher)
        weighted_per_vertex_loss = per_vertex_loss * vertex_weights

        if enable_robust_fitting:
            # Only compute loss on inliers (mask out outliers)
            masked_loss = weighted_per_vertex_loss[inlier_mask]
            weights_sum = vertex_weights[inlier_mask].sum()
            data_loss = masked_loss.sum() / weights_sum if weights_sum > 0 else torch.tensor(0.0, device=device)
        else:
            # Use all vertices with weights
            data_loss = weighted_per_vertex_loss.sum() / vertex_weights.sum()

        # Beta regularization: encourage average body shape (betas close to 0)
        beta_reg = torch.sum(params['betas'] ** 2)

        # Scale regularization: encourage scale close to 1.0
        scale_reg = torch.sum((params['scale'] - 1.0) ** 2)

        # VPoser regularization: encourage plausible body poses
        vposer_loss = torch.tensor(0.0, device=device)
        if vposer is not None:
            # Encode body pose to latent space and decode back
            latent_code = vposer.encode(params['body_pose'])
            reconstructed_pose = vposer.decode(latent_code)

            # Loss is the difference between actual pose and VPoser reconstruction
            vposer_loss = torch.mean((params['body_pose'] - reconstructed_pose) ** 2)

        # Total loss with regularization
        loss = data_loss + current_lambda_betas * beta_reg + current_lambda_vposer * vposer_loss + lambda_scale * scale_reg

        # Backward pass and optimization step
        loss.backward()
        optimizer.step()

        # Update progress bar
        if i % 10 == 0 or i == iterations - 1:
            num_inliers = inlier_mask.sum().item()
            loss_str = f"Total: {loss.item():.6f} | Data: {data_loss.item():.6f} | β: {beta_reg.item():.6f} | Scale: {params['scale'].item():.4f}"
            if vposer is not None:
                loss_str += f" | VP: {vposer_loss.item():.6f}"
            if enable_robust_fitting:
                loss_str += f" | Inliers: {num_inliers}/{len(inlier_mask)}"
                loss_str += f" | λ_β: {current_lambda_betas:.0e}, λ_VP: {current_lambda_vposer:.0e}"
            pbar.set_description(loss_str)

    # Print final results
    print("\n" + "="*60)
    print("OPTIMIZATION COMPLETE")
    print("="*60)
    print(f"Final losses:")
    print(f"  Total loss: {loss.item():.6f}")
    print(f"  Data loss (mesh fitting): {data_loss.item():.6f}")
    print(f"  Beta regularization: {beta_reg.item():.6f}")
    print(f"  Scale regularization: {scale_reg.item():.6f}")
    print(f"  Optimized scale: {params['scale'].item():.4f}")
    if vposer is not None:
        print(f"  VPoser regularization: {vposer_loss.item():.6f}")
    if enable_robust_fitting:
        num_inliers = inlier_mask.sum().item()
        num_outliers = len(inlier_mask) - num_inliers
        num_critical_inliers = (inlier_mask & critical_mask).sum().item()
        print(f"\nRobust fitting summary:")
        print(f"  Final inliers: {num_inliers} ({100*num_inliers/len(inlier_mask):.1f}%)")
        print(f"    - Critical (face/hands/feet): {num_critical_inliers}")
        print(f"    - Non-critical body: {num_inliers - num_critical_inliers}")
        print(f"  Final outliers: {num_outliers} ({100*num_outliers/len(inlier_mask):.1f}%)")
        print(f"  Final regularization weights:")
        print(f"    λ_beta: {current_lambda_betas:.0e}")
        print(f"    λ_vposer: {current_lambda_vposer:.0e}")
    # Record the final result.
    result_path = os.path.join(output_dir, 'final_result.txt')
    with open(result_path, 'w') as f:
        f.write("OPTIMIZATION COMPLETE\n")
        f.write("="*60 + "\n")
        f.write(f"Final losses:\n")
        f.write(f"  Total loss: {loss.item():.6f}\n")
        f.write(f"  Data loss (mesh fitting): {data_loss.item():.6f}\n")
        f.write(f"  Beta regularization: {beta_reg.item():.6f}\n")
        f.write(f"  Scale regularization: {scale_reg.item():.6f}\n")
        f.write(f"  Optimized scale: {params['scale'].item():.4f}\n")
        if vposer is not None:
            f.write(f"  VPoser regularization: {vposer_loss.item():.6f}\n")
        if enable_robust_fitting:
            num_inliers = inlier_mask.sum().item()
            num_outliers = len(inlier_mask) - num_inliers
            num_critical_inliers = (inlier_mask & critical_mask).sum().item()
            f.write(f"\nRobust fitting summary:\n")
            f.write(f"  Final inliers: {num_inliers} ({100*num_inliers/len(inlier_mask):.1f}%)\n")
            f.write(f"    - Critical (face/hands/feet): {num_critical_inliers}\n")
            f.write(f"    - Non-critical body: {num_inliers - num_critical_inliers}\n")
            f.write(f"  Final outliers: {num_outliers} ({100*num_outliers/len(inlier_mask):.1f}%)\n")
            f.write(f"  Final regularization weights:\n")
            f.write(f"    λ_beta: {current_lambda_betas:.0e}\n")
            f.write(f"    λ_vposer: {current_lambda_vposer:.0e}\n")

    # Compute final per-region errors
    with torch.no_grad():
        output = smplx_model(
            global_orient=params['global_orient'],
            transl=params['transl'],
            betas=params['betas'],
            body_pose=params['body_pose'],
            left_hand_pose=params['left_hand_pose'],
            right_hand_pose=params['right_hand_pose'],
            jaw_pose=params['jaw_pose'],
            leye_pose=params['leye_pose'],
            reye_pose=params['reye_pose'],
            expression=params['expression'],
            return_verts=True
        )
        smplx_vertices = output.vertices[0]
        smplx_vertices_scaled = smplx_vertices * params['scale']
        smplx_corresponding = smplx_vertices_scaled[correspondence_torch]
        per_vertex_errors = torch.sqrt(torch.sum((human_vertices_torch - smplx_corresponding) ** 2, dim=1))

        face_error = per_vertex_errors[face_mask].mean().item() if face_mask.sum() > 0 else 0
        hands_feet_error = per_vertex_errors[hands_feet_mask].mean().item() if hands_feet_mask.sum() > 0 else 0
        body_error = per_vertex_errors[~critical_mask].mean().item() if (~critical_mask).sum() > 0 else 0

        print(f"\nPer-region fitting errors (RMSE):")
        print(f"  Face: {face_error:.6f}")
        print(f"  Hands/Feet: {hands_feet_error:.6f}")
        print(f"  Body (non-critical): {body_error:.6f}")

    print("="*60 + "\n")

    # Save optimized parameters
    print("Saving optimized parameters...")
    params_numpy = {}
    for key in params.keys():
        params_numpy[key] = params[key].detach().cpu().numpy()

    # Save masks
    params_numpy['inlier_mask'] = inlier_mask.detach().cpu().numpy()
    params_numpy['face_mask'] = face_mask.detach().cpu().numpy()
    params_numpy['hands_feet_mask'] = hands_feet_mask.detach().cpu().numpy()
    params_numpy['critical_mask'] = critical_mask.detach().cpu().numpy()

    params_path = os.path.join(output_dir, 'optimized_params.pkl')
    with open(params_path, 'wb') as f:
        pickle.dump(params_numpy, f)
    print(f"Parameters saved to: {params_path}")

    # Generate and save optimized mesh
    print("Generating optimized mesh...")
    with torch.no_grad():
        output = smplx_model(
            global_orient=params['global_orient'],
            transl=params['transl'],
            betas=params['betas'],
            body_pose=params['body_pose'],
            left_hand_pose=params['left_hand_pose'],
            right_hand_pose=params['right_hand_pose'],
            jaw_pose=params['jaw_pose'],
            leye_pose=params['leye_pose'],
            reye_pose=params['reye_pose'],
            expression=params['expression'],
            return_verts=True
        )

        optimized_vertices = output.vertices[0].detach().cpu().numpy()
        # Apply scale to vertices
        optimized_vertices = optimized_vertices * params['scale'].detach().cpu().numpy()
        optimized_faces = smplx_model.faces

    # Save as OBJ
    mesh_path = os.path.join(output_dir, 'optimized_smplx.obj')
    optimized_mesh = trimesh.Trimesh(vertices=optimized_vertices, faces=optimized_faces, process=False)
    optimized_mesh.export(mesh_path)
    print(f"Optimized mesh saved to: {mesh_path}")

    # Save visualization with region coloring
    print("\nSaving region visualization...")
    # Create vertex colors:
    # - Blue for face
    # - Green for hands/feet
    # - Yellow for body inliers
    # - Red for outliers (clothing/hair)
    vertex_colors = np.zeros((len(human_vertices), 4))

    face_mask_np = face_mask.cpu().numpy()
    hands_feet_mask_np = hands_feet_mask.cpu().numpy()
    inlier_mask_np = inlier_mask.cpu().numpy()

    # Red for outliers
    vertex_colors[~inlier_mask_np] = [255, 0, 0, 255]
    # Yellow for body inliers
    vertex_colors[inlier_mask_np & ~face_mask_np & ~hands_feet_mask_np] = [255, 255, 0, 255]
    # Green for hands/feet
    vertex_colors[hands_feet_mask_np] = [0, 255, 0, 255]
    # Blue for face
    vertex_colors[face_mask_np] = [0, 0, 255, 255]

    colored_mesh = trimesh.Trimesh(
        vertices=human_vertices,
        faces=human_faces,
        vertex_colors=vertex_colors,
        process=False
    )
    region_vis_path = os.path.join(output_dir, 'region_visualization.obj')
    colored_mesh.export(region_vis_path)
    print(f"Region visualization saved to: {region_vis_path}")
    print("  Color coding:")
    print("    - Blue: Face (always inlier, {:.0f}x weight)".format(face_loss_weight))
    print("    - Green: Hands/Feet (always inlier)")
    print("    - Yellow: Body inliers")
    print("    - Red: Outliers (likely clothing/hair)")

    print("\nDone!")

def main():
    parser = argparse.ArgumentParser(
        description='Optimize SMPL-X parameters to fit a human mesh with regularization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage (basic):
  python script.py --human_mesh human.obj --smplx_model_dir ./models --smplx_uv smplx_uv.obj \\
                   --output_dir ./output --vposer_path ./V02_05 --iterations 5000

Example usage (with robust fitting for clothing/hair + enhanced face alignment):
  python script.py --human_mesh human.obj --smplx_model_dir ./models --smplx_uv smplx_uv.obj \\
                   --output_dir ./output --vposer_path ./V02_05 --iterations 5000 \\
                   --enable_robust_fitting --face_loss_weight 10.0
        """
    )

    parser.add_argument('--human_mesh', type=str, required=True,
                       help='Path to human mesh with UV vertex colors')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for optimized parameters and mesh')
    parser.add_argument('--smplx_model_dir', type=str, default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/models"),
                       help='Directory containing SMPL-X model files')
    parser.add_argument('--smplx_uv', type=str, default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/models/smplx_uv.obj"),
                       help='Path to smplx_uv.obj file')
    parser.add_argument('--vposer_path', type=str, default=str(Path(__file__).resolve().parents[2] / "pretrained/SMPLX-Params/V02_05"),
                       help='Path to VPoser v2.0 directory')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate (default: 1e-3)')
    parser.add_argument('--iterations', type=int, default=10000,
                       help='Number of optimization iterations (default: 10000)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to use (default: cuda)')
    parser.add_argument('--gender', type=str, default='neutral',
                       choices=['neutral', 'male', 'female'],
                       help='SMPL-X gender (default: neutral)')

    # Basic regularization (used when robust fitting is disabled)
    parser.add_argument('--lambda_betas', type=float, default=1e-3,
                       help='Weight for beta regularization when not using robust fitting (default: 1e-2)')
    parser.add_argument('--lambda_vposer', type=float, default=1e-2,
                       help='Weight for VPoser regularization when not using robust fitting (default: 1e-1)')
    parser.add_argument('--lambda_scale', type=float, default=0.0,
                       help='Weight for scale regularization (default: 1e-3)')

    # Robust fitting parameters
    parser.add_argument('--enable_robust_fitting', action='store_true',
                       help='Enable progressive robust optimization with outlier masking')
    parser.add_argument('--outlier_percentile', type=float, default=90,
                       help='Percentile threshold for outlier detection (default: 90, meaning top 10%% are outliers)')
    parser.add_argument('--outlier_update_interval', type=int, default=5000,
                       help='Update outlier mask every N iterations (default: 1000)')
    # parser.add_argument('--lambda_betas_init', type=float, default=1e-2,
    #                    help='Initial beta regularization weight for robust fitting (default: 1e-2)')
    # parser.add_argument('--lambda_betas_final', type=float, default=1e-3,
    #                    help='Final beta regularization weight for robust fitting (default: 1e-3)')
    parser.add_argument('--lambda_betas_init', type=float, default=1e-3,
                       help='Initial beta regularization weight for robust fitting (default: 1e-2)')
    parser.add_argument('--lambda_betas_final', type=float, default=1e-4,
                       help='Final beta regularization weight for robust fitting (default: 1e-3)')
    parser.add_argument('--lambda_vposer_init', type=float, default=1e-1,
                       help='Initial VPoser regularization weight for robust fitting (default: 1e-1)')
    parser.add_argument('--lambda_vposer_final', type=float, default=1e-2,
                       help='Final VPoser regularization weight for robust fitting (default: 1e-2)')

    # Face alignment enhancement
    parser.add_argument('--face_loss_weight', type=float, default=100.0,
                       help='Weight multiplier for face vertices (default: 5.0, higher = better face alignment)')

    args = parser.parse_args()

    optimize_smplx(
        human_mesh_path=args.human_mesh,
        smplx_model_dir=args.smplx_model_dir,
        smplx_uv_path=args.smplx_uv,
        output_dir=args.output_dir,
        vposer_path=args.vposer_path,
        lr=args.lr,
        iterations=args.iterations,
        device=args.device,
        gender=args.gender,
        lambda_betas=args.lambda_betas,
        lambda_vposer=args.lambda_vposer,
        lambda_scale=args.lambda_scale,
        enable_robust_fitting=args.enable_robust_fitting,
        # enable_robust_fitting=True,  # updata outliers every 5000 iters, and decay regularization weights
        outlier_percentile=args.outlier_percentile,
        outlier_update_interval=args.outlier_update_interval,
        lambda_betas_init=args.lambda_betas_init,
        lambda_betas_final=args.lambda_betas_final,
        lambda_vposer_init=args.lambda_vposer_init,
        lambda_vposer_final=args.lambda_vposer_final,
        face_loss_weight=args.face_loss_weight
    )


if __name__ == '__main__':
    main()
