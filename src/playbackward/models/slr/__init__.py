"""The backbone architectures, vendored from SLR_2024 @ b626bf3.

Docstring only, no imports: `import playbackward` must still work with numpy alone, and these modules all
import torch at module scope. `tests/test_imports.py::VENDORED` exempts this package from the
contract precisely because nothing here is reachable from the top-level import.

`pose_tgcn.GCN_muti_att` — despite the name it is **not** an ST-GCN: it folds time into the feature
dimension (`input_feature = 50 frames × 2`), uses a *learned* 96×96 attention matrix rather than the
skeleton adjacency, and has no temporal convolution. It exposes no temporal sequence and no CLS, so
only the matched family (negatives on the pooled feature) runs on it.

`signert.SignERT` — their best. A transformer over per-frame tokens with a CLS token; the matched
family's negatives read its CLS.

The four pose hosts of configs/matrix.yaml, grouped by what each does about temporal
position:

    no temporal position, PROVABLY permutation-invariant over frames
        spoter.SPOTER_paper          `self.pos` is [1,1,D], the SAME vector added to every frame, so
                                     it is a bias and not a position. The encoder is permutation-
                                     equivariant and the decoder is a single class query with cross-
                                     attention and no self-attention, which is permutation-invariant
                                     over the memory. Hence encoder(x) == encoder(reverse(x)),
                                     identically. This is true of the official repo too, where
                                     `self.pos` is built from `row_embed[0]` alone. Every temporal
                                     negative is null on it: the matrix runs only its CE arm.

    absolute position
        signert.SignERT              sinusoidal, plus the importance gate
        pose_tgcn.GCN_muti_att       position is implicit — time is folded into the channel axis.

    learned per-frame position
        gcn_bert.GCN_BERT            `LearnedPosEmbed` is [1, seq_len, 1], over a spatial GCN. Needs
                                     the fixed 50-frame crop, which `slr/dataloader.py` already
                                     gives it by name.

The invariance claim on spoter is asserted, not assumed: see `tests/test_encoders.py`,
which fails if it stops holding.
"""
