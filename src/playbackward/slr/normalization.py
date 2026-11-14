# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/normalization/normalization.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import numpy as np
import copy

class KeypointNormalizer:
    def __init__(self, body_section_dict: dict):
        self.body_section_dict = body_section_dict

    def normalize_keypoints_to_unit_box(
        self,
        keypoints: np.ndarray,
        eps: float = 1e-5,
        padding: float = 0.15
    ) -> np.ndarray:
        """
        Normalizes keypoints to a [0, 1] range using anatomical proportions,
        centering and scaling based on shoulder and elbow distance.

        Args:
            keypoints (np.ndarray): Array of shape [T, N, 2] with keypoint coordinates.
            eps (float): Small constant to avoid division by zero.
            padding (float): Margin applied to keep normalized keypoints inside [0, 1].

        Returns:
            np.ndarray: Normalized keypoints of shape [T, N, 2].
        """
        kps = copy.deepcopy(keypoints)
        T, N, _ = kps.shape

        # Key anatomical indices
        idxs = {name: self.body_section_dict.get(name) for name in [
            "pose_chest_middle_up", "pose_left_shoulder", "pose_right_shoulder",
            "pose_left_elbow", "pose_right_elbow"
        ]}
        if None in idxs.values():
            raise ValueError("Missing keypoint indices: chest, shoulders, or elbows.")

        # 1. Compute global center using percentiles to ignore outliers
        valid_mask = (kps >= 0.1) & (kps <= 0.9)
        safe_kps = np.where(valid_mask, kps, np.nan)
        all_kps = safe_kps.reshape(-1, 2)

        low_q, high_q = 5, 95
        min_xy = np.nanpercentile(all_kps, low_q, axis=0)
        max_xy = np.nanpercentile(all_kps, high_q, axis=0)
        mean_xy = (min_xy + max_xy) / 2.0

        # 2. Global centering
        kps -= mean_xy[np.newaxis, np.newaxis, :]

        # 3. Anatomical scaling
        l_sh = kps[:, idxs["pose_left_shoulder"]]
        r_sh = kps[:, idxs["pose_right_shoulder"]]
        l_el = kps[:, idxs["pose_left_elbow"]]
        r_el = kps[:, idxs["pose_right_elbow"]]

        dist_x = np.abs(l_sh[:, 0] - r_sh[:, 0])
        scale_x = np.clip(np.mean(dist_x), eps, None)

        delta_y_l = np.abs(l_sh[:, 1] - l_el[:, 1])
        delta_y_r = np.abs(r_sh[:, 1] - r_el[:, 1])
        dist_y = 0.5 * (delta_y_l + delta_y_r)
        scale_y = np.clip(np.mean(dist_y), eps, None)

        kps[:, :, 0] /= scale_x
        kps[:, :, 1] /= scale_y

        # 4. Final normalization into unit box with padding
        safe_kps = np.where(valid_mask, kps, np.nan)
        all_kps = safe_kps.reshape(-1, 2)

        min_xy = np.nanpercentile(all_kps, low_q, axis=0)
        max_xy = np.nanpercentile(all_kps, high_q, axis=0)
        bbox_size = np.linalg.norm(max_xy - min_xy, axis=0)
        bbox_size = np.clip(bbox_size, eps, None)

        kps /= bbox_size
        kps *= (1.0 - 2 * padding)
        kps += 0.5  # center in [0, 1] with padding

        return kps

    def apply_normalization(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Applies normalization to a keypoint sequence and preserves (0,0) invalid points.

        Args:
            depth_map (np.ndarray): Array of shape [T, K, 2] to normalize.

        Returns:
            np.ndarray: Normalized array with (0,0) points preserved.
        """
        mask_x = depth_map[:, :, 0] <= 0
        mask_y = depth_map[:, :, 1] <= 0

        depth_map = self.normalize_keypoints_to_unit_box(depth_map)

        # Restore invalid keypoints after normalization
        depth_map[mask_x, 0] = 0
        depth_map[mask_y, 1] = 0

        return depth_map
