# Vendored from SLR_2024/Gloss/SignLanguageRecognition @ b626bf3, Src/datasets/augmentations/augmentations_torch.py
#
# Copied rather than reimplemented, so that "our port differs from their code" can never explain a
# gap: the only edits are import paths and the removal of wandb/dotenv. The recipe that runs it is
# `RECIPE` in scripts/train/train_slr.py.
# Behavioural changes are listed here — a silent divergence would reopen the question this
# vendoring exists to close (does our copy behave like theirs?).

import torch

from .spatial import AugmentationSpatial
from .temporal import AugmentationTemporal


class Augmentation:
    def __init__(self, region_indices, body_section_dict,allow_flip,symmetric_index, device='gpu',
                 border_augs: bool = False):
        self.aug_spatial  = AugmentationSpatial(region_indices, body_section_dict, symmetric_index,device)
        self.aug_temporal = AugmentationTemporal()
        self.device = device

        if allow_flip:
            # Diccionarios de augmentaciones espaciales
            self.spatial_augmentations = {
                0: self._rotate,
                1: self._shear_perspective,
                2: self._shear_squeeze,
                3: self._arm_joint_rotate,
                4: self._zoom,
                5: self._flip,
                6: self._drop_random_region
            }
        else:
            # Diccionarios de augmentaciones espaciales
            self.spatial_augmentations = {
                0: self._rotate,
                1: self._shear_perspective,
                2: self._shear_squeeze,
                3: self._arm_joint_rotate,
                4: self._zoom,
                5: self._drop_random_region
            }
            
        # Diccionarios de augmentaciones temporales
        # DIVERGENCE FROM THE VENDORED PIPELINE, see docs/paper/protocol.md.
        #
        # `_repeat_first_frame` and `_repeat_last_frame` pad up to 19 copies of one frame onto ONE
        # border (`temporal.py:61-68`). Reversal moves that constant run to the other border, so the
        # positive and the reversal negative become separable by a single integer -- frozen frames
        # near the head minus frozen frames near the tail -- with no representation of the sign's
        # motion. `val_augmentation=0`, so the cue exists in training and not at evaluation, which
        # is the shape that looks like success: high odd energy in the CLS, none of it usable by the
        # classifier. That is the border cue (docs/paper/protocol.md, the border check) arriving through `augment`, the one stage docs/paper/protocol.md
        # exempts from the commutation requirement.
        #
        # Measured on the real sampling chain (dataset.py:200-202, 3 of 10 functions behind a 50%
        # gate): 0.5 * (1 - C(8,3)/C(10,3)) = 0.2667 of training clips carried it.
        #
        # CORRECTED, having been MEASURED rather than reasoned about. This comment used
        # to certify the other eight as safe and say "`_scale_up`/`_scale_down` interpolate the
        # whole clip; `_repeat_frames` duplicates uniformly along the clip, not at an end". That was
        # FALSE for all three, as later measurement showed. Measured over 800 draws each:
        #
        #     _repeat_frames   P(head>tail) 0.2275  P(head<tail) 0.1950  P(separable) 0.4225
        #     _scale_up                     0.9025               0.0000               0.9025
        #     _scale_down                   0.0512               0.0000               0.0512
        #     the five trims                0.0000               0.0000               0.0000
        #
        # `_scale_up` is `_repeat_first_frame` with n = 1 and no mirrored twin: `mode='nearest'`
        # floors the source index, so on any upsample output index 1 maps back to input 0. End to
        # end that left 21% of clips separable AFTER the two repeat functions were removed -- the
        # first fix closed two thirds of the hole and the comment claimed all of it.
        #
        # The five trims ARE safe, as claimed: a trim leaves no signature in the frames it keeps,
        # and the protocol allows a temporal crop as an A2. The other three are fixed at source in
        # `temporal.py` (linear interpolation with both endpoints pinned; no border index in the
        # duplication draw). A certification written from reading is what let this survive.
        #
        # `border_augs=True` restores the vendored set exactly, so the reproduction check remains
        # runnable. The keys are rebuilt contiguously: `dataset.py:201` samples from
        # `range(len(temporal_augmentations))` and `apply_temporal` falls back to the identity on a
        # missing key, so deleting keys 1 and 2 without renumbering would silently turn draws into
        # no-ops rather than into a smaller set.
        # `_repeat_frames` goes too, and the reason is COMPOSITION -- a per-function measurement
        # cannot show it. Alone, with the border indices excluded
        # from its draw, it measures 0.0000. But `dataset.py:203` draws 3 of 8 in a random ORDER, and
        # a duplicate placed in the interior slides onto the border as soon as a trim follows it:
        # `_repeat_frames -> _cut_frames` 0.4075, `-> _shift_backward` 0.3000, `-> _shift_forward`
        # 0.2650, `-> _start_frames` 0.2600, `-> _select_ordered` 0.1175 over 400 draws each on real
        # clips. End to end that left 2.77% +/- 0.59% of training clips with a literal constant run
        # at exactly one border, against 0.00% with augmentation off.
        #
        # Duplication is the only mechanism in the set that creates a constant run at all: linear
        # interpolation produces distinct values and the five trims copy frames without repeating
        # them. So the whole class goes behind the same flag, and the default set is SEVEN functions
        # -- two interpolations and the five trims. This line said six; the count matters because the
        # border-cue rate above is computed from it.
        temporal = []
        if border_augs:
            temporal += [self._repeat_frames, self._repeat_first_frame, self._repeat_last_frame]
        temporal += [self._scale_up, self._scale_down, self._shift_forward, self._shift_backward,
                     self._cut_frames, self._select_ordered, self._start_frames]
        self.temporal_augmentations = dict(enumerate(temporal))

    # --------- SPATIAL FUNCTIONS ----------
    def _rotate(self, x): return self.aug_spatial.augment_rotate(x, angle_range=(-20, 20))
    def _shear_perspective(self, x): return self.aug_spatial.augment_shear(x, shear_type="perspective", squeeze_ratio=(-0.3, 0.3))
    def _shear_squeeze(self, x): return self.aug_spatial.augment_shear(x, shear_type="squeeze", squeeze_ratio=(0.3, -0.3))
    def _arm_joint_rotate(self, x): return self.aug_spatial.augment_arm_joint_rotate(x, prob=0.75, angle_range=(-20, 20))
    def _zoom(self, x): return self.aug_spatial.augment_shear(x, shear_type="zoom", squeeze_ratio=(-0.5, 0.5))
    def _drop_random_region(self, x): return self.aug_spatial.drop_random_region_from_selected(x, region_probs = [0.2,0.5,0.1,0.2])# [0.3,0.2,0.2,0.3])
    def _flip(self, x): return self.aug_spatial.augment_flip(x)

    # --------- TEMPORAL FUNCTIONS ----------
    def _repeat_frames(self, x): return self.aug_temporal.repeat_frames(x, num_repeats=20)
    def _repeat_first_frame(self, x): return self.aug_temporal.repeat_first_last_frame(x, num_repeats=20, first=True)
    def _repeat_last_frame(self, x): return self.aug_temporal.repeat_first_last_frame(x, num_repeats=20, first=False)
    def _scale_up(self, x): return self.aug_temporal.temporal_scale(x, scale_factor=1.25)
    def _scale_down(self, x): return self.aug_temporal.temporal_scale(x, scale_factor=0.75)
    def _shift_forward(self, x): return self.aug_temporal.temporal_shift(x, shift_factor=0.2)
    def _shift_backward(self, x): return self.aug_temporal.temporal_shift(x, shift_factor=-0.2)
    def _cut_frames(self, x): return self.aug_temporal.cut_frames(x, scale_factor=0.75)
    def _select_ordered(self, x): return self.aug_temporal.select_ordered_frames(x, scale_factor=0.75)
    def _start_frames(self, x): return self.aug_temporal.start_frames(x)

    # --------- APPLY METHODS ----------
    def apply_spatial(self, selected_aug: int, depth_map_original: torch.Tensor) -> torch.Tensor:
        func = self.spatial_augmentations.get(selected_aug, lambda x: x)
        return func(depth_map_original)

    def apply_temporal(self, selected_aug: int, depth_map_original: torch.Tensor) -> torch.Tensor:
        func = self.temporal_augmentations.get(selected_aug, lambda x: x)
        return func(depth_map_original)
