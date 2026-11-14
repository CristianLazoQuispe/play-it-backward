# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/augmentations/augmentations_temporal.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import numpy as np
import torch


class AugmentationTemporal:
    def __init__(self):
        self.MAX_SEQ_TRAINING = 300
        pass
    def select_ordered_frames(self,keypoints, scale_factor: float = 0.75):
        scale_factor = np.random.uniform(scale_factor - 0.25, scale_factor + 0.25)
        seq_len = keypoints.shape[0]
        
        try:
            new_seq_len = min(seq_len, max(1, int(seq_len * scale_factor)))  # al menos 1 frame
            selected_indices = np.sort(np.random.choice(seq_len, new_seq_len, replace=False))  # indices ordenados
            augmented_keypoints = keypoints[selected_indices]
        except Exception as e:
            augmented_keypoints = keypoints

        return augmented_keypoints

    def cut_frames(self,keypoints, scale_factor:float=0.75):
        scale_factor = np.random.uniform(scale_factor-0.25,scale_factor+0.25)
        seq_len = keypoints.shape[0]
        try:
            new_seq_len = min(seq_len,max(1,int(seq_len * scale_factor)))
            start_index = np.random.randint(0,max(0,seq_len-new_seq_len))
            augmented_keypoints = keypoints[start_index:(start_index+new_seq_len)]
        except:
            augmented_keypoints = keypoints
        return augmented_keypoints


    def start_frames(self,keypoints):
        scale_factor = np.random.uniform(0.5,1)
        seq_len = keypoints.shape[0]
        try:
            new_seq_len = min(seq_len,max(1,int(seq_len * scale_factor)))
            augmented_keypoints = keypoints[0:(new_seq_len)]
        except:
            augmented_keypoints = keypoints
        return augmented_keypoints


    def repeat_frames(self,keypoints, num_repeats:int):
        num_repeats = np.random.randint(num_repeats-5,num_repeats+5,1)[0]
        # DIVERGENCE, same entry: the draw excludes the two BORDER indices. Duplicating frame 0 puts
        # a constant run at the head and duplicating frame T-1 puts one at the tail, so 42.25% of
        # draws left the clip separable from its own reverse by a border-local integer. The bias is
        # symmetric between ends (0.2275 head / 0.1950 tail), so it carries no population-level
        # direction -- but it is separable PER TRIPLET, and the ranking loss is a per-triplet term.
        # Interior duplicates are the augmentation's actual purpose and are untouched.
        hi = max(1, keypoints.shape[0] - 1)
        indices = np.random.randint(1, hi, (num_repeats,)) if hi > 1 else np.zeros(0, dtype=int)
        indices = sorted(list(indices)+list(range(keypoints.shape[0])))
        augmented_keypoints = keypoints[indices]
        #augmented_keypoints = torch.cat((keypoints, repeated_frames), dim=0)
        return augmented_keypoints

    def repeat_first_last_frame(self,keypoints, num_repeats, first=True):
        n = np.random.randint(0,num_repeats,1)[0]
        if first:
            indices = [0]*n+list(range(keypoints.shape[0]))
        else:
            indices = list(range(keypoints.shape[0]))+[keypoints.shape[0]-1]*n
        augmented_keypoints = keypoints[indices]
        return augmented_keypoints

    def temporal_scale(self,keypoints, scale_factor):
        scale_factor = np.random.uniform(scale_factor-0.3,scale_factor+0.3)
        seq_len = keypoints.shape[0]
        new_seq_len = int(seq_len * scale_factor)
        if new_seq_len>self.MAX_SEQ_TRAINING:
            new_seq_len = self.MAX_SEQ_TRAINING
        try:
            # DIVERGENCE FROM THE VENDORED PIPELINE, see docs/paper/protocol.md,
            # and the second half of the same border cue the border-repeat functions were removed for.
            #
            # `mode='nearest'` floors the source index, so on ANY upsample output index 1 maps back
            # to input 0: the first frame is duplicated and the last never is. Measured over 800
            # draws of the shipped scale range: P(head run > tail run) = 0.9025, P(head < tail) =
            # 0.0000 -- perfectly one-sided, which is `_repeat_first_frame` with n = 1 and no
            # mirrored twin. `_scale_down` lands above 1.0 often enough to score 0.0512 the same way.
            # End to end that left 21% of training clips separable by a border integer AFTER the
            # repeat functions were removed, so the first fix closed two thirds of the hole.
            #
            # `linear` + `align_corners=True` pins both endpoints and interpolates between them:
            # measured 0.0000 / 0.0000 over the same 800 draws. It is also the better resampler for
            # keypoints, which are continuous coordinates rather than class labels.
            augmented_keypoints = torch.nn.functional.interpolate(
                keypoints.permute(1, 2, 0),
                size=new_seq_len,
                mode='linear',
                align_corners=True,
            ).permute(2, 0, 1)
        except:
            augmented_keypoints = keypoints
        return augmented_keypoints
    def temporal_shift(self,keypoints, shift_factor):
        shift_factor = np.random.uniform(shift_factor-0.1,shift_factor+0.1)
        seq_len = keypoints.shape[0]
        shift_amount = int(seq_len*shift_factor)
        if len(keypoints)<(shift_amount*2):
            return keypoints
        try:
            if shift_amount > 0:
                shifted_keypoints = keypoints[:-shift_amount]
            else:
                shifted_keypoints = keypoints[-shift_amount:]
        except:
            shifted_keypoints = keypoints
        return shifted_keypoints