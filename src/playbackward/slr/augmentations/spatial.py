# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/augmentations/augmentations_spatial.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import cv2
import math
import copy
import torch
import random
import logging
import numpy as np


class AugmentationSpatial:
    def __init__(self,region_indices, body_section_dict,symmetric_index, device='gpu'):
        self.body_section_dict = body_section_dict
        self.device = device
        self.region_indices = region_indices
        self.symmetric_index = symmetric_index

        left_arm_ids  = ['pose_chest_middle_up', 'pose_left_shoulder', 'pose_left_elbow',   'pose_left_wrist']#,  'pose_left_hand_root']
        right_arm_ids = ['pose_chest_middle_up', 'pose_right_shoulder', 'pose_right_elbow', 'pose_right_wrist']#, 'pose_right_hand_root']

        self.ARM_IDENTIFIERS_ORDER = [
            [body_section_dict[_id] for _id in left_arm_ids],
            [body_section_dict[_id] for _id in right_arm_ids]
        ]


    def _random_pass(self, prob: float) -> bool:
        return random.random() < prob

    def _rotate_torch(self, origin, points, angle: float):
        if isinstance(origin, tuple):
            ox, oy = origin
        else:
            ox, oy = origin[:, 0].unsqueeze(1), origin[:, 1].unsqueeze(1)

        rotated = torch.zeros_like(points)#.to(device=self.device)
        rotated[:, :, 0] = ox + torch.cos(angle) * (points[:, :, 0] - ox) - torch.sin(angle) * (points[:, :, 1] - oy)
        rotated[:, :, 1] = oy + torch.sin(angle) * (points[:, :, 0] - ox) + torch.cos(angle) * (points[:, :, 1] - oy)
        return rotated

    def augment_rotate(self, keypoints: torch.Tensor, angle_range: tuple, origin=(0.5, 0.5)) -> torch.Tensor:
        angle = torch.tensor(math.radians(random.uniform(*angle_range)))
        return self._rotate_torch(origin, keypoints, angle)

    def augment_flip(self,keypoints : torch.Tensor):
        keypoints = keypoints[:,self.symmetric_index,:]
        keypoints[:,:,0] = 1-keypoints[:,:,0]
        return keypoints

    def normalize_keypoints(self,keypoints_np):
        """
        """

        if keypoints_np.ndim == 2:
            keypoints_np = keypoints_np[None, ...]  # shape: (1, N, 2)

        x = keypoints_np[..., 0]
        y = keypoints_np[..., 1]

        x_min = x.min()
        x_max = x.max()
        y_min = y.min()
        y_max = y.max()
    
        x_range = max(x_max - x_min, 1e-5)
        y_range = max(y_max - y_min, 1e-5)

        # Normalize
        x_norm = (x - x_min) / x_range
        y_norm = (y - y_min) / y_range

        normed = np.stack([x_norm, y_norm], axis=-1)

        return normed, (x_min, x_range), (y_min, y_range)


    def augment_shear(self, keypoints: torch.Tensor, shear_type: str, squeeze_ratio: tuple, p= 0.5) -> torch.Tensor:
        src = np.array([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=np.float32)
        keypoints_np = keypoints.cpu().numpy().astype(np.float32)
        mini_ = np.min(keypoints_np)
        maxi_ = np.max(keypoints_np)

        if shear_type == "squeeze":
            move_l = random.uniform(*squeeze_ratio)
            move_r = random.uniform(*squeeze_ratio)

            if random.random() > p:
                dest = np.array([[0 + move_l, 1], [1 - move_r, 1], [0 + move_l, 0], [1 - move_r, 0]], dtype=np.float32)
            else:
                dest = np.array([[0, 1 + move_l], [1, 1 + move_l], [0, 0 - move_r], [1, 0 - move_r]], dtype=np.float32)

        elif shear_type == "perspective":
            mini_ = np.min(keypoints_np)
            maxi_ = np.max(keypoints_np)
            if mini_ <0 or maxi_>1:
                keypoints_np, kp_min, kp_range = self.normalize_keypoints(keypoints_np)

            dest = np.array([
                [0 + random.uniform(*squeeze_ratio), 1 + random.uniform(*squeeze_ratio)],
                [1 + random.uniform(*squeeze_ratio), 1 + random.uniform(*squeeze_ratio)],
                [0 + random.uniform(*squeeze_ratio), 0 + random.uniform(*squeeze_ratio)],
                [1 + random.uniform(*squeeze_ratio), 0 + random.uniform(*squeeze_ratio)]
            ], dtype=np.float32)

        elif shear_type == "zoom":
            move_xy = random.uniform(*squeeze_ratio)

            x_max, y_max = keypoints_np[0].max(axis=0)
            x_min, y_min = keypoints_np[0].min(axis=0)

            width  = x_max - x_min
            height = y_max - y_min
            size   = max(width, height)
            #print("move_xy:",move_xy)
            #print("size:",size)
            MIN_SIZE = 0.3
            MAX_SIZE = 1

            # Avoid zooming in when already too large
            if size >= MAX_SIZE and move_xy > 0:
                move_xy = 0.0

            # Avoid zooming out when already too small
            if size <= MIN_SIZE and move_xy < 0:
                move_xy = 0.0

            # Also guards against overflow outside [0, 1]
            safe_margin = 0.175
            if ((y_max)*(1+move_xy))>(1+safe_margin):# or (x_max)*(1+move_xy)>0.5:
                move_xy = (1+safe_margin)/(y_max)-1
            #print("(height)*(1-2*move_xy):",(height)*(1+2*move_xy))
            if ((height)*(1+2*move_xy))<MIN_SIZE:# or (x_max)*(1+move_xy)>0.5:
                move_xy = ((MIN_SIZE)/(height)-1)/2
            #print("(height),(1-2*move_xy):",(height),(1+2*move_xy))
            #print("(height)*(1-2*move_xy):",(height)*(1+2*move_xy))
            #print("move_xy, -max_move_xy_neg, max_move_xy_pos",move_xy, -max_move_xy_neg, max_move_xy_pos)
            #move_xy = np.clip(move_xy, -safe_margin, 1+safe_margin)
            #print("final move_xy:",move_xy)
            dest = np.array([
                [0 - move_xy, 1 + move_xy], [1 + move_xy, 1 + move_xy],
                [0 - move_xy, 0 - move_xy], [1 + move_xy, 0 - move_xy]
            ], dtype=np.float32)
        else:
            logging.error(f"Invalid shear type: {shear_type}")
            return keypoints

        mtx = cv2.getPerspectiveTransform(src, dest)
        transformed = cv2.perspectiveTransform(keypoints_np, mtx)

        mini = np.min(transformed)
        maxi = np.max(transformed)
        mini_ = np.min(keypoints_np)
        maxi_ = np.max(keypoints_np)

        if mini < -1000 or maxi > 1000:
            print("[Warning SHEAR] For inputs_total has extreme values.")
            if mini < -100 or maxi > 100:
                print(f"[Warning SHEAR] Extreme values detected in inputs")
        if mini < -5 or maxi > 5:
            print("")
            print("shear_type:",shear_type)
            print("src:",src)
            print("dest:",dest)
            print(f"[Warning SHEAR] Input Original - Min: {mini_}, Max: {maxi_}")
            print(f"[Warning SHEAR] Input Transformed - Min: {mini}, Max: {maxi}")
            print("keypoints_np:",keypoints_np.shape)
            transformed = keypoints_np
                    
        return torch.from_numpy(transformed)#.to(device=self.device)

    def augment_arm_joint_rotate(self, keypoints: torch.Tensor, prob: float, angle_range: tuple) -> torch.Tensor:
        for arm in self.ARM_IDENTIFIERS_ORDER:
            for i in range(len(arm) - 1):
                origin = keypoints[:, arm[i], :]
                target_idx = [arm[i + 1]]
                if self._random_pass(prob):
                    angle = torch.tensor(math.radians(random.uniform(*angle_range))) 
                    keypoints[:, target_idx, :] = self._rotate_torch(origin, keypoints[:, target_idx, :], angle)
        return keypoints


    def drop_random_region_from_selected(self, keypoints: np.ndarray, region_idx=None, region_probs = [1,2,0,1]) -> np.ndarray:
        if region_idx is None:
            region_probs = np.array(region_probs)/sum(region_probs)
            region_idx = random.choices(range(len(self.region_indices)),weights=region_probs,k=1)[0]
        selected = self.region_indices[region_idx]
        keypoints = copy.deepcopy(keypoints)
        keypoints[:, selected, :] = 0
        return keypoints