# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/Dataset.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import torch
import random
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset

from .augmentations.dispatcher import Augmentation
from .filtering import FilteringPose
from .normalization import KeypointNormalizer
from .data_utils import get_dataset_from_hdf5  # assumed utility function

# The original resolved the keypoint layout by relative path from its own repo root. Both files are
# tracked here under data/layouts/, so the defaults below point at them absolutely — the same class
# of adaptation as the import rewrites, and it keeps the layout a repo asset rather than a cwd
# assumption. Nothing else about the class changes.
_LAYOUT_DIR = Path(__file__).resolve().parents[3] / "data" / "layouts"
_POINTS_96 = str(_LAYOUT_DIR / "points_96.csv")
_CONNECTIONS_96 = str(_LAYOUT_DIR / "connections_96.csv")


class SignertDataset(Dataset):
    """
    Custom PyTorch Dataset for loading keypoint-based gesture/action data.

    This dataset supports:
    - Augmentations (spatial/temporal)
    - Frame filtering (hands, invalids, motion)
    - Normalization to unit space
    - Imbalance-aware sampling (via augmentation factor)
    """

    def __init__(
        self,
        dataset_filename: str,
        transform=None,
        has_augmentation: bool = False,
        augmentations_prob: float = 0.5,
        landmarks_ref: str = _POINTS_96,
        dict_labels_dataset=None,
        inv_dict_labels_dataset=None,
        factor: int = 2,
        device: str = 'cuda',
        min_frames_possible: int = 5,
        path_points: str = _CONNECTIONS_96,
        args=None,
    ):
        self.device = device
        self.args = args
        self.transform = transform
        self.factor = factor
        self.has_augmentation = has_augmentation
        self.augmentations_prob = augmentations_prob
        self.path_points = path_points

        print(" self.has_augmentation:", self.has_augmentation)
        self.h5file,self.keys,self.video_name, labels, encoded_labels, dict_labels_dataset, inv_dict_labels_dataset, body_part,symmetric_index = get_dataset_from_hdf5(
            path=dataset_filename,
            landmarks_ref=landmarks_ref,
            dict_labels_dataset=dict_labels_dataset,
            inv_dict_labels_dataset=inv_dict_labels_dataset,
            use_filter_frames=False,
            min_frames_possible=min_frames_possible
        )

        #self.data = video_dataset
        self.body_section_dict = self.get_keypoints_index(body_part)
        self.labels = encoded_labels
        self.text_labels = list(labels)
        self.dict_labels_dataset = dict_labels_dataset
        self.inv_dict_labels_dataset = inv_dict_labels_dataset

        self.label_freq = Counter(self.labels)
        max_frequency = self.factor * max(self.label_freq.values())
        self.factors = {label: int(max_frequency / count + 0.5) for label, count in self.label_freq.items()}

        # Label-to-index mapping
        self.labels_ids = {}
        if not has_augmentation:
            for idx, label in enumerate(self.labels):
                self.labels_ids.setdefault(label, []).append(idx)

        #print("self.factors:",self.factors)
        print("len(self.labels):",len(self.labels))
        if self.has_augmentation:
            print("USING BALANCE!")
            self.map_ids_augmentation = self.get_ids_augmentation()
            print("len self.map_ids_augmentation:",len(self.map_ids_augmentation.keys()))

        # Index setup for region-based dropout
        body_dict = self.body_section_dict
        self.left_hand_idxs  =  [body_dict[k] for k in body_dict if k.startswith("leftHand")  or k == "pose_left_wrist"]
        self.right_hand_idxs =  [body_dict[k] for k in body_dict if k.startswith("rightHand") or k == "pose_right_wrist"]
        self.face_idxs       =  [body_dict[k] for k in body_dict if k.startswith("face")]
        self.pose_indices    =  list(set(list(range(len(body_dict))))-set(self.left_hand_idxs + self.right_hand_idxs+self.face_idxs))

        #self.region_indices  =  [self.pose_indices, self.left_hand_idxs, self.face_idxs, self.left_hand_idxs, self.left_hand_idxs]
        # index lists per body region
        self.region_indices = [self.pose_indices,self.left_hand_idxs,self.right_hand_idxs,self.face_idxs]

        #self.region_indices  =  [self.pose_indices, self.left_hand_idxs, self.right_hand_idxs, self.face_idxs, self.right_hand_idxs, self.right_hand_idxs]
        #self.region_indices  =  [self.pose_indices, self.left_hand_idxs, self.right_hand_idxs, self.face_idxs]

        # Augmentations & preprocessing
        self.augmentation   = Augmentation(self.region_indices, self.body_section_dict,allow_flip=args.allow_flip,symmetric_index=symmetric_index, device=self.device,
                                           border_augs=bool(getattr(args, "border_augs", 0)))
        self.filtering_pose = FilteringPose(left_hand_idxs=self.left_hand_idxs, right_hand_idxs=self.right_hand_idxs)
        self.normalizer     = KeypointNormalizer(self.body_section_dict)
        self.connections    = self.get_connections()

    def get_keypoints_index(self, body_part):
        section_dict   = {part: idx for idx, part in enumerate(body_part)}
        return  section_dict

    def get_connections(self):
        df = pd.read_csv(self.path_points)
        df = df.dropna(subset=["origin", "target"])
        origin = (df.origin - 1).to_numpy()
        target = (df.target - 1).to_numpy()
        connections = np.stack([origin, target], axis=1)
        connections[-1] = [connections[0][0], connections[-1][1]]
        return connections

    def get_ids_augmentation(self):
        map_ids = {}
        labels_ids = {}
        count = sum(self.factors[label] for label in self.labels)

        indices = list(range(count))
        random.shuffle(indices)

        idx_global = 0
        for idx, label in enumerate(self.labels):
            for _ in range(self.factors[label]):
                map_ids[indices[idx_global]] = idx
                labels_ids.setdefault(label, []).append(indices[idx_global])
                idx_global += 1

        self.labels_ids = labels_ids
        return map_ids

    def __getsingleitem(self, idx):
        
        #depth_map  = copy.deepcopy(self.data[idx])
        
        key   = self.keys[idx]
        entry = self.h5file[key]
        depth_map = np.transpose(np.array(entry['data']), (0, 2, 1))  # [T, V, 2]
        
        label      = torch.tensor([self.labels[idx]], dtype=torch.long)#.to(self.device)
        video_name = self.video_name[idx].decode('utf-8') + "-" + self.text_labels[idx]

        #"""
        # Optional filters
        if self.args.use_filter_hands:
            depth_map, _ = self.filtering_pose.filter_frames_with_visible_hands(depth_map, self.args.hand_threshold)
        if self.args.use_filter_zeros:
            depth_map, _ = self.filtering_pose.filter_invalid_frames(depth_map, threshold=self.args.zero_threshold)
        if self.args.use_filter_mov:
            depth_map, _ = self.filtering_pose.filter_frames_by_motion(depth_map, motion_threshold=self.args.mov_threshold)

        #"""
        if self.args.use_normalization:
            depth_map = self.normalizer.apply_normalization(depth_map=depth_map)
        depth_map = torch.from_numpy(depth_map)

        # Apply transforms & augmentations
        if self.transform:
            depth_map = self.transform(depth_map)
            n_spatial_func  = len(self.augmentation.spatial_augmentations.keys())
            n_temporal_func = len(self.augmentation.temporal_augmentations.keys())
            n_spatial_aug   = int(self.args.n_spatial_aug)
            n_temporal_aug  = int(self.args.n_temporal_aug)
            
            if n_spatial_aug >0:
                if self.args.drophand_first:
                    n_spatial_func -=1
                    n_spatial_aug  -=1
                    if random.random() > 0.5:
                        depth_map = self.augmentation.aug_spatial.drop_random_region_from_selected(depth_map)

                #x1_min = depth_map.min().item()
                #x1_max = depth_map.max().item()
                #print(f"depth_map ORIGINAL  min: {x1_min:.4f}, max: {x1_max:.4f}")

                if random.random() > 0.5 and (n_spatial_aug)>0:
                    for aug_id in random.sample(range(n_spatial_func),n_spatial_aug):
                        depth_map = self.augmentation.apply_spatial(aug_id, depth_map)
                        #x1_min = depth_map.min().item()
                        #x1_max = depth_map.max().item()
                        #print(f"depth_map SPATIAL  min: {x1_min:.4f}, max: {x1_max:.4f}")
            if n_temporal_aug>0:
                if random.random() > 0.5:
                    for aug_id in random.sample(range(n_temporal_func),n_temporal_aug):
                        #print("T depth_map input :",depth_map.shape)
                        depth_map = self.augmentation.apply_temporal(aug_id, depth_map)
                        #print("T depth_map output:",depth_map.shape)
                        #x1_min = depth_map.min().item()
                        #x1_max = depth_map.max().item()
                        #print(f"depth_map TEMPORAL  min: {x1_min:.4f}, max: {x1_max:.4f}")
        
        if self.args.use_clamp:
            depth_map = torch.clamp(depth_map, 0.0, 1.0)
        depth_map -= 0.5  # Center around 0
        return depth_map, label, video_name

    def __getitem__(self, idx_aug):
        idx = self.map_ids_augmentation[idx_aug] if self.has_augmentation else idx_aug
        depth_map, label, video_name = self.__getsingleitem(idx)
        return depth_map, label, video_name, [idx]

    def __len__(self):
        return len(self.map_ids_augmentation) if self.has_augmentation else len(self.labels)