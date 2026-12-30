"""Semantic UV correspondences for SMPL-X fitting."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Thresholds:
    min_region_ratio: float = 0.012
    min_segment_ratio: float = 0.002
    min_upper_agreement: float = 0.83
    min_distal_conflict: float = 0.80
    min_patch_ratio: float = 0.005
    max_mirror_distance: float = 0.025
    min_valid_ratio: float = 0.95


def arm_components(faces, mask):
    """Find the largest connected regions in the arm-labelled subgraph."""
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges = edges[mask[edges].all(axis=1)]
    graph = coo_matrix((np.ones(len(edges), np.uint8), edges.T), shape=(len(mask),) * 2)
    _, labels = connected_components(graph.tocsr(), directed=False)
    counts = np.bincount(labels[mask])
    for i in np.argsort(-counts)[:7]:
        if counts[i] > 80:
            yield np.flatnonzero(labels == i)


def decode_uv(values):
    # glb_to_obj.py exports six decimal places.
    return np.round(values[:, :2] / 255.0, 6)


class ArmRepair:
    def __init__(self, vertices, joints, uv, thresholds=Thresholds()):
        if vertices.shape != (len(joints), 3) or uv.shape != (len(joints), 2):
            raise ValueError("The SMPL-X template and UV atlas are incompatible")
        self.xyz = vertices
        self.joints = joints
        self.uv = uv
        self.tree = cKDTree(uv)
        self.arm = np.isin(joints, [16, 17, 18, 19, 20, 21]) | (joints >= 25)
        self.limits = thresholds

    def _mirror(self, indices, left):
        # Mirror in the neutral template only. Image coordinates can be misleading.
        pool = np.flatnonzero(self.arm & ((self.xyz[:, 0] > 0) == left))
        reflected = self.xyz[indices] * np.array([-1, 1, 1])
        distance, nearest = cKDTree(self.xyz[pool]).query(reflected)
        colors = np.rint(self.uv[pool[nearest]] * 255).clip(0, 255).astype(np.uint8)
        # Check the actual 8-bit values after quantization.
        mapped = self.tree.query(decode_uv(colors))[1]
        valid = ((distance < self.limits.max_mirror_distance) & self.arm[mapped]
                 & ((self.xyz[mapped, 0] > 0) == left))
        return colors, valid

    def apply(self, rgba, faces):
        """Update R/G in place. Return a decision report and two fitting masks."""
        n, limits = len(rgba), self.limits
        indices = self.tree.query(decode_uv(rgba))[1]
        joints = self.joints[indices]
        upper = np.isin(joints, [16, 17])
        fore = np.isin(joints, [18, 19])
        hand = np.isin(joints, [20, 21]) | (joints >= 25)
        left = self.xyz[indices, 0] > 0
        arm = self.arm[indices]
        regions, anchors = [], []
        supported = np.zeros(n, dtype=bool)
        for ids in arm_components(faces, arm):
            if len(ids) < n * limits.min_region_ratio:
                continue
            segments = [ids[m[ids]] for m in (upper, fore, hand)]
            if min(map(len, segments)) < n * limits.min_segment_ratio:
                continue
            shares = [float(left[s].mean()) for s in segments]
            side = shares[0] > 0.5
            conflicts = [1 - f if side else f for f in shares]
            region = dict(vertices=len(ids), left_fraction_upper_fore_hand=shares,
                          side="left" if side else "right", changed=0)
            regions.append(region)
            if 1 - conflicts[0] < limits.min_upper_agreement:
                region["decision"] = "ambiguous_upper_arm"
                continue
            supported[ids] = True
            anchors.append((ids, side, max(conflicts[1:]), region))

        for ids, side, conflict, region in anchors:
            if not any(other != side for _, other, _, _ in anchors):
                region["decision"] = "missing_opposite_anchor"
                continue
            if conflict < limits.min_distal_conflict:
                region["decision"] = "insufficient_conflict"
                continue
            patch = ids[(left[ids] != side) & (fore[ids] | hand[ids])]
            if len(patch) < n * limits.min_patch_ratio:
                region["decision"] = "small_patch"
                continue
            colors, valid = self._mirror(indices[patch], side)
            if valid.mean() < limits.min_valid_ratio:
                region["decision"] = "uncertain_mirror"
                continue
            rgba[patch[valid], :2] = colors[valid]
            region.update(decision="repaired", changed=int(valid.sum()))

        changed = sum(r["changed"] for r in regions)
        report = dict(vertices=n, regions=regions, changed=changed)
        if not changed:
            return report, None
        masks = dict(isolated=arm & ~supported, trusted=supported & (fore | hand),
                     supported=supported)
        report.update(isolated_arm_labels=int(masks["isolated"].sum()),
                      trusted_vertices=int(masks["trusted"].sum()))
        return report, masks

def prepare_uv(vertices, faces, uv, atlas, model_dir, gender):
    """Keep the source mesh intact. Share only changed UVs with rigging."""
    models = Path(model_dir) / "smplx"
    template = models / "SMPLX_NEUTRAL.npz"
    if not template.is_file():
        template = models / f"SMPLX_{gender.upper()}.npz"
    with np.load(template, allow_pickle=False) as params:
        engine = ArmRepair(params["v_template"], params["weights"].argmax(axis=1), atlas)
    return refine_uv(engine, vertices, faces, uv)


def refine_uv(engine, vertices, faces, uv):
    # The NVWA GLB stores the two channels as 8-bit vertex colors.
    source = np.rint(uv * 255).clip(0, 255).astype(np.uint8)
    corrected = source.copy()
    report, masks = engine.apply(corrected, faces)
    print(f"-> Semantic UV: {report['changed']}/{len(uv)} updated")
    if masks is None:
        return uv, None, None

    ids = np.flatnonzero((corrected != source).any(axis=1))
    if len(ids) != report["changed"]:
        raise RuntimeError("Invalid semantic UV update count")
    result = uv.copy()
    result[ids] = decode_uv(corrected[ids])
    patch = {
        "count": len(vertices),
        "indices": ids.astype(np.int32),
        "positions": vertices[ids].astype(np.float32),
        "values": corrected[ids],
    }
    return result, masks, patch
