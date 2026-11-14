# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/filters/filtering.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import numpy as np

class FilteringPose:
    def __init__(self, left_hand_idxs=None, right_hand_idxs=None):
        """
        Initializes the filter with optional left/right hand keypoint indices.
        """
        self.left_hand_idxs = left_hand_idxs
        self.right_hand_idxs = right_hand_idxs

    def filter_invalid_frames(self, seq_keypoints: np.ndarray, threshold: float = 0.7):
        """
        Filters frames based on the proportion of zero-valued keypoints (i.e., (0,0) coordinates).

        Args:
            seq_keypoints (np.ndarray): Keypoints array of shape [T, K, 2]
            threshold (float): Maximum allowed ratio of invalid keypoints per frame

        Returns:
            filtered_frames (np.ndarray): Filtered keypoints
            valid_mask (np.ndarray): Boolean mask of valid frames
        """
        is_zero    = np.all(seq_keypoints <= 0, axis=-1)  # shape: [T, K]
        zero_ratio = np.mean(is_zero, axis=1)          # shape: [T]
        #print("zero_ratio stats:", zero_ratio.min(), zero_ratio.max(), zero_ratio.mean())
        valid_mask = zero_ratio < threshold
        #print("valid_mask.shape",valid_mask.shape)
        #print(valid_mask[:10],valid_mask[-10:])
        filtered_frames = seq_keypoints[valid_mask]

        if len(filtered_frames) == 0:
            filtered_frames = seq_keypoints[:2]
            valid_mask = np.array([True, True] + [False] * (len(seq_keypoints) - 2))

        return filtered_frames, valid_mask

    def filter_frames_by_motion(self, seq_keypoints: np.ndarray, motion_threshold: float = 1.0):
        """
        Filters out frames that do not exhibit sufficient motion.

        Args:
            seq_keypoints (np.ndarray): Keypoints array of shape [T, K, 2]
            motion_threshold (float): Minimum average distance between consecutive frames

        Returns:
            filtered_frames (np.ndarray): Filtered keypoints
            valid_mask (np.ndarray): Boolean mask of valid frames
        """
        T = seq_keypoints.shape[0]
        if T < 2:
            return seq_keypoints, np.array([True] * T)

        diffs = seq_keypoints[1:] - seq_keypoints[:-1]         # [T-1, K, 2]
        distances = np.linalg.norm(diffs, axis=-1)             # [T-1, K]
        avg_motion = np.mean(distances, axis=1)                # [T-1]

        motion_mask = avg_motion > motion_threshold            # [T-1]
        valid_mask = np.zeros(T, dtype=bool)
        valid_mask[1:] = motion_mask

        filtered_frames = seq_keypoints[valid_mask]

        if len(filtered_frames) < 2:
            filtered_frames = seq_keypoints[:2]
            valid_mask = np.zeros(T, dtype=bool)
            valid_mask[:2] = True

        return filtered_frames, valid_mask

    def filter_frames_with_visible_hands(self, seq_keypoints: np.ndarray, hand_threshold: float = 0.01):
        """
        Filters frames where both hands are essentially invisible (i.e., all keypoints are near zero).

        Args:
            seq_keypoints (np.ndarray): Keypoints array of shape [T, K, 2]
            hand_threshold (float): Minimum average magnitude per hand to be considered visible

        Returns:
            filtered_frames (np.ndarray): Filtered keypoints
            valid_mask (np.ndarray): Boolean mask of valid frames
        """
        if self.left_hand_idxs is None or self.right_hand_idxs is None:
            raise ValueError("Left and right hand keypoint indices must be provided.")

        T = seq_keypoints.shape[0]
        left_hand = seq_keypoints[:, self.left_hand_idxs]     # [T, num_left, 2]
        right_hand = seq_keypoints[:, self.right_hand_idxs]   # [T, num_right, 2]

        mag_left = np.abs(left_hand).mean(axis=(1, 2))         # [T]
        mag_right = np.abs(right_hand).mean(axis=(1, 2))       # [T]

        left_valid = mag_left > hand_threshold
        right_valid = mag_right > hand_threshold
        valid_mask = left_valid | right_valid

        filtered_frames = seq_keypoints[valid_mask]

        if len(filtered_frames) < 2:
            filtered_frames = seq_keypoints[:2]
            valid_mask = np.zeros(T, dtype=bool)
            valid_mask[:2] = True

        return filtered_frames, valid_mask
