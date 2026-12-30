import os
import json
from typing import *
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from ..representations import Voxel
from ..renderers import VoxelRenderer
from .components import StandardDatasetBase, ImageConditionedMixin
from .. import models
from ..utils.render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics
import utils3d


class SSVisMixin:
    def __init__(
        self,
        *args,
        pretrained_ss_dec: str = 'JeffreyXiang/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16.json',
        ss_dec_path: Optional[str] = None,
        ss_dec_ckpt: Optional[str] = None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.ss_dec = None
        self.pretrained_ss_dec = pretrained_ss_dec
        self.ss_dec_path = ss_dec_path
        self.ss_dec_ckpt = ss_dec_ckpt
        
    def _loading_ss_dec(self):
        if self.ss_dec is not None:
            return
        if self.ss_dec_path is not None:
            cfg = json.load(open(os.path.join(self.ss_dec_path, 'config.json'), 'r'))
            decoder = getattr(models, cfg['models']['decoder']['name'])(**cfg['models']['decoder']['args'])
            ckpt_path = os.path.join(self.ss_dec_path, 'ckpts', f'decoder_{self.ss_dec_ckpt}.pt')
            decoder.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_ss_dec)
        self.ss_dec = decoder.cuda().eval()

    def _delete_ss_dec(self):
        del self.ss_dec
        self.ss_dec = None

    @torch.no_grad()
    def decode_latent(self, z, batch_size=4):
        self._loading_ss_dec()
        ss = []
        if self.normalization:
            z = z * self.std.to(z.device) + self.mean.to(z.device)
        for i in range(0, z.shape[0], batch_size):
            ss.append(self.ss_dec(z[i:i+batch_size]))
        ss = torch.cat(ss, dim=0)
        self._delete_ss_dec()
        return ss

    @torch.no_grad()
    def visualize_sample(self, x_0: Union[torch.Tensor, dict]):
        x_0 = x_0 if isinstance(x_0, torch.Tensor) else x_0['gt_z']
        x_0 = self.decode_latent(x_0.cuda())
        
        renderer = VoxelRenderer()
        renderer.rendering_options.resolution = 512
        renderer.rendering_options.ssaa = 4
        
        # build camera
        yaw = [0, np.pi/2, np.pi, 3*np.pi/2]
        yaw_offset = -16 / 180 * np.pi
        yaw = [y + yaw_offset for y in yaw]
        pitch = [20 / 180 * np.pi for _ in range(4)]
        exts, ints = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaw, pitch, 2, 30)

        images = []
        
        # Build each representation
        x_0 = x_0.cuda()
        for i in range(x_0.shape[0]):
            coords = torch.nonzero(x_0[i, 0] > 0, as_tuple=False)
            resolution = x_0.shape[-1]
            color = coords / resolution
            rep = Voxel(
                origin=[-0.5, -0.5, -0.5],
                voxel_size=1/resolution,
                coords=coords,
                attrs=color,
                layout={
                    'color': slice(0, 3),
                }
            )
            image = torch.zeros(3, 1024, 1024).cuda()
            tile = [2, 2]
            for j, (ext, intr) in enumerate(zip(exts, ints)):
                res = renderer.render(rep, ext, intr, colors_overwrite=color)
                image[:, 512 * (j // tile[1]):512 * (j // tile[1] + 1), 512 * (j % tile[1]):512 * (j % tile[1] + 1)] = res['color']
            images.append(image)
            
        return torch.stack(images)


class SS(SSVisMixin, StandardDatasetBase):
    """
    Sparse structure latent dataset
    
    Args:
        roots (str): path to the dataset
        min_aesthetic_score (float): minimum aesthetic score
        normalization (dict): normalization stats
        pretrained_ss_dec (str): name of the pretrained sparse structure decoder
        ss_dec_path (str): path to the sparse structure decoder, if given, will override the pretrained_ss_dec
        ss_dec_ckpt (str): name of the sparse structure decoder checkpoint
    """
    def __init__(self,
        roots: str,
        *,
        resolution: int = 64,
        min_aesthetic_score: float = 5.0,
        unknown_mask_mode: str = 'global',
        unknown_mask_dilation: int = 4,
        random_incom_mask_prob: float = 0.0,
        random_incom_mask_ratio_min: float = 0.0,
        random_incom_mask_ratio_max: float = 0.0,
        random_incom_mask_min_keep: int = 1,
        expand_incom_variants: bool = True,
        normalization: Optional[dict] = None,
        pretrained_ss_dec: str = 'JeffreyXiang/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16',
        ss_dec_path: Optional[str] = None,
        ss_dec_ckpt: Optional[str] = None,
    ):
        self.resolution = 64
        self.min_aesthetic_score = min_aesthetic_score
        self.unknown_mask_mode = unknown_mask_mode
        self.unknown_mask_dilation = unknown_mask_dilation
        self.random_incom_mask_prob = float(random_incom_mask_prob)
        self.random_incom_mask_ratio_min = float(random_incom_mask_ratio_min)
        self.random_incom_mask_ratio_max = float(random_incom_mask_ratio_max)
        self.random_incom_mask_min_keep = int(random_incom_mask_min_keep)
        self.expand_incom_variants = bool(expand_incom_variants)
        self.normalization = normalization
        self.value_range = (0, 1)
        self._variant_spec_cache = {}

        if self.random_incom_mask_ratio_min > self.random_incom_mask_ratio_max:
            raise ValueError(
                f"random_incom_mask_ratio_min ({self.random_incom_mask_ratio_min}) must be <= "
                f"random_incom_mask_ratio_max ({self.random_incom_mask_ratio_max})."
            )
        
        super().__init__(
            roots,
            pretrained_ss_dec=pretrained_ss_dec,
            ss_dec_path=ss_dec_path,
            ss_dec_ckpt=ss_dec_ckpt,
        )

        if self.expand_incom_variants:
            self._expand_instances_from_incom_variants()
        
        if self.normalization is not None:
            self.mean = torch.tensor(self.normalization['mean']).reshape(-1, 1, 1, 1)
            self.std = torch.tensor(self.normalization['std']).reshape(-1, 1, 1, 1)

    @staticmethod
    def _metadata_value(
        metadata: Optional[pd.Series],
        keys: Sequence[str],
        default: Optional[str] = None,
    ) -> Optional[str]:
        if metadata is None:
            return default
        for key in keys:
            if key not in metadata.index:
                continue
            value = metadata[key]
            if pd.isna(value):
                continue
            value = str(value).strip()
            if value:
                return value
        return default

    def _get_sample_metadata(self, instance: str) -> Optional[pd.Series]:
        if instance not in self.metadata.index:
            return None
        metadata = self.metadata.loc[instance]
        if isinstance(metadata, pd.DataFrame):
            metadata = metadata.iloc[0]
        return metadata

    def _resolve_sample_instances(self, root, instance: str) -> Dict[str, str]:
        metadata = self._get_sample_metadata(instance)
        gt_instance = self._metadata_value(
            metadata,
            ['gt_mesh', 'gt_instance', 'complete_mesh'],
            default=instance,
        )
        incom_instance = self._metadata_value(
            metadata,
            ['incom_mesh', 'incom_instance', 'incomplete_mesh'],
            default=instance,
        )
        cond_default = incom_instance
        cond_instance = self._metadata_value(
            metadata,
            ['cond_mesh', 'cond_instance', 'image_cond_mesh', 'image_cond_instance'],
            default=cond_default,
        )
        render_root = root.get('render_cond') if isinstance(root, dict) else None
        if render_root is not None:
            if os.path.isdir(os.path.join(render_root, instance)):
                cond_instance = instance
            elif not os.path.isdir(os.path.join(render_root, cond_instance)):
                if os.path.isdir(os.path.join(render_root, incom_instance)):
                    cond_instance = incom_instance
                elif os.path.isdir(os.path.join(render_root, gt_instance)):
                    cond_instance = gt_instance

        return {
            'gt_instance': gt_instance,
            'incom_instance': incom_instance,
            'cond_instance': cond_instance,
        }

    @staticmethod
    def _strip_incom_suffix(instance: str) -> str:
        return instance[:-6] if instance.endswith('_incom') else instance

    @staticmethod
    def _with_incom_suffix(instance: str) -> str:
        return instance if instance.endswith('_incom') else f'{instance}_incom'

    def _infer_gt_instance(self, incom_instance: str, gt_candidates: Sequence[str]) -> Optional[str]:
        if incom_instance in gt_candidates:
            return incom_instance

        matches = []
        for candidate in gt_candidates:
            if not incom_instance.startswith(candidate):
                continue
            if len(incom_instance) == len(candidate):
                matches.append(candidate)
                continue
            next_char = incom_instance[len(candidate)]
            if not next_char.isalnum():
                matches.append(candidate)
        if not matches:
            return None
        return max(matches, key=len)

    def _scan_variant_specs(self, root, gt_candidates: Sequence[str]) -> Dict[str, List[Dict[str, str]]]:
        ss_root = Path(root['ss_latent'])
        render_root = Path(root['render_cond']) if 'render_cond' in root else None
        gt_candidate_set = {str(x) for x in gt_candidates}
        gt_latent_files = {path.stem for path in ss_root.glob('*.npz') if not path.stem.endswith('_incom')}
        specs_by_gt: Dict[str, List[Dict[str, str]]] = {}

        for incom_path in sorted(ss_root.glob('*_incom.npz')):
            incom_instance = self._strip_incom_suffix(incom_path.stem)
            gt_instance = None
            if incom_instance in gt_latent_files:
                gt_instance = incom_instance
            else:
                gt_instance = self._infer_gt_instance(incom_instance, gt_candidates)
            if gt_instance is None or gt_instance not in gt_candidate_set:
                continue

            cond_instance = incom_instance
            if render_root is not None and not (render_root / cond_instance).is_dir():
                if (render_root / gt_instance).is_dir():
                    cond_instance = gt_instance

            specs_by_gt.setdefault(gt_instance, []).append({
                'sample_id': incom_instance,
                'gt_mesh': gt_instance,
                'incom_mesh': incom_instance,
                'cond_mesh': cond_instance,
            })

        return specs_by_gt

    def _expand_instances_from_incom_variants(self) -> None:
        if len(self.instances) == 0:
            return

        original_instances = list(self.instances)
        original_metadata = self.metadata.copy()
        expanded_instances = []
        expanded_metadata = []
        root_to_candidates: Dict[str, List[str]] = {}

        for root, instance in original_instances:
            cache_key = root['ss_latent'] if isinstance(root, dict) else str(root)
            root_to_candidates.setdefault(cache_key, []).append(str(instance))

        for root, instance in original_instances:
            cache_key = root['ss_latent'] if isinstance(root, dict) else str(root)
            if cache_key not in self._variant_spec_cache:
                self._variant_spec_cache[cache_key] = self._scan_variant_specs(root, root_to_candidates[cache_key])
            specs = self._variant_spec_cache[cache_key].get(str(instance), [])
            if not specs:
                specs = [{
                    'sample_id': str(instance),
                    'gt_mesh': str(instance),
                    'incom_mesh': str(instance),
                    'cond_mesh': str(instance),
                }]

            row = original_metadata.loc[str(instance)]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]

            for spec in specs:
                sample_row = row.copy()
                for key, value in spec.items():
                    sample_row[key] = value
                expanded_instances.append((root, spec['sample_id']))
                expanded_metadata.append(pd.DataFrame([sample_row], index=[spec['sample_id']]))

        if expanded_metadata:
            self.instances = expanded_instances
            self.metadata = pd.concat(expanded_metadata, axis=0)
            self.metadata.index.name = original_metadata.index.name

    def _load_voxel_grid(self, ply_path: str) -> torch.Tensor:
        position = utils3d.io.read_ply(ply_path)[0]
        coords = ((torch.tensor(position) + 0.5) * self.resolution).long().contiguous()
        coords = coords.clamp_(0, self.resolution - 1)
        ss = torch.zeros(1, self.resolution, self.resolution, self.resolution, dtype=torch.long)
        ss[:, coords[:, 0], coords[:, 1], coords[:, 2]] = 1
        return ss

    def _build_unknown_mask(self, incom_ss: torch.Tensor) -> torch.Tensor:
        if self.unknown_mask_mode == 'global':
            return (~incom_ss.bool()).long()
        if self.unknown_mask_mode != 'local':
            raise ValueError(f'Unknown unknown_mask_mode: {self.unknown_mask_mode}')

        radius = max(int(self.unknown_mask_dilation), 1)
        kernel = 2 * radius + 1
        incom = incom_ss.float().unsqueeze(0)
        dilated = F.max_pool3d(incom, kernel_size=kernel, stride=1, padding=radius)
        local_band = (dilated[0] > 0) & ~incom_ss.bool()
        return local_band.long()

    def _apply_random_incom_voxel_mask(
        self,
        incom_ss: torch.Tensor,
        incom_z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.random_incom_mask_prob <= 0.0 or torch.rand(()) >= self.random_incom_mask_prob:
            return incom_ss, incom_z
        if self.random_incom_mask_ratio_max <= 0.0:
            return incom_ss, incom_z

        occupied_coords = torch.nonzero(incom_ss[0] > 0, as_tuple=False)
        occupied_count = int(occupied_coords.shape[0])
        max_droppable = max(occupied_count - max(self.random_incom_mask_min_keep, 0), 0)
        if occupied_count == 0 or max_droppable == 0:
            return incom_ss, incom_z

        drop_ratio = float(
            torch.empty(1).uniform_(self.random_incom_mask_ratio_min, self.random_incom_mask_ratio_max)
        )
        num_drop = min(int(round(occupied_count * drop_ratio)), max_droppable)
        if num_drop <= 0:
            return incom_ss, incom_z

        chosen = occupied_coords[torch.randperm(occupied_count)[:num_drop]]
        masked_ss = incom_ss.clone()
        masked_ss[0, chosen[:, 0], chosen[:, 1], chosen[:, 2]] = 0

        latent_resolution = int(incom_z.shape[-1])
        if self.resolution % latent_resolution != 0:
            raise ValueError(
                f"Voxel resolution {self.resolution} is not divisible by latent resolution {latent_resolution}."
            )
        ratio = self.resolution // latent_resolution
        latent_occ = F.max_pool3d(masked_ss.float().unsqueeze(0), kernel_size=ratio, stride=ratio, padding=0)[0, 0] > 0
        masked_z = incom_z.clone()
        masked_z[:, ~latent_occ] = 0

        return masked_ss, masked_z
  
    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata.copy()

        if 'mesh_id' not in metadata.columns:
            metadata['mesh_id'] = metadata.index.astype(str)
        else:
            missing_mesh_id = metadata['mesh_id'].isna() | (metadata['mesh_id'].astype(str).str.strip() == '')
            metadata.loc[missing_mesh_id, 'mesh_id'] = metadata.index.astype(str)[missing_mesh_id]

        if 'pose_id' not in metadata.columns:
            metadata['pose_id'] = pd.NA

        pose_series = metadata['pose_id']
        is_base_mesh = pose_series.isna() | (pose_series.astype(str).str.strip() == '')

        if 'ss_latent_encoded' in metadata.columns:
            gt_marker = metadata['ss_latent_encoded'].eq(True)
            stats['Rows with gt latent marker'] = int(gt_marker.sum())
        else:
            gt_marker = pd.Series(False, index=metadata.index)
            stats['Rows with gt latent marker'] = 0

        metadata = metadata[is_base_mesh | gt_marker].copy()
        stats['Base meshes'] = int(is_base_mesh.sum())
        stats['Trainable gt meshes'] = len(metadata)
        return metadata, stats
                
    def get_instance(self, root, instance):
        sample_instances = self._resolve_sample_instances(root, instance)
        gt_instance = sample_instances['gt_instance']
        incom_instance = sample_instances['incom_instance']
        cond_instance = sample_instances['cond_instance']

        gt_latent = np.load(os.path.join(root['ss_latent'], f'{gt_instance}.npz'))
        incom_latent_name = self._with_incom_suffix(incom_instance)
        incom_latent = np.load(os.path.join(root['ss_latent'], f'{incom_latent_name}.npz'))
        gt_z = torch.tensor(gt_latent['z']).float()
        incom_z = torch.tensor(incom_latent['z']).float()

        # voxel_root = os.path.join(root['base'], 'voxels')
        # incom_ss = None
        # incom_voxel_path = os.path.join(voxel_root, f'{instance}_incom.ply')
        # if self.random_incom_mask_prob > 0.0:
        #     if not os.path.exists(incom_voxel_path):
        #         raise FileNotFoundError(
        #             f"Random incom voxel masking is enabled, but {incom_voxel_path} was not found."
        #         )
        #     incom_ss = self._load_voxel_grid(incom_voxel_path)

        if self.normalization is not None:
            gt_z = (gt_z - self.mean) / self.std
            incom_z = (incom_z - self.mean) / self.std
        # if incom_ss is not None:
        #     incom_ss, incom_z = self._apply_random_incom_voxel_mask(incom_ss, incom_z)

        pack = {
            'gt_z': gt_z,
            'incom_z': incom_z,
            '_gt_instance': gt_instance,
            '_cond_instance': cond_instance,
        }
        return pack


class ImageConditionedSS(ImageConditionedMixin, SS):
    """
    Image-conditioned sparse structure dataset
    """
    pass
    
