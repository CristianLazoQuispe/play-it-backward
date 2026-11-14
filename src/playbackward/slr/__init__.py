"""The SLR_2024 pipeline, vendored — the baseline that actually reaches its published numbers.

The reproduction check (the pose host reproduces its published accuracy) is a precondition for every method claim,
so this package exists to make the working recipe reproducible inside `playbackward` instead of
approximated.

**Copied, not reimplemented.** Every module here comes from
`SLR_2024/Gloss/SignLanguageRecognition @ b626bf3`, edited only for import paths and to drop wandb
and dotenv. That is deliberate: reimplementing would put "our version differs from theirs" back on
the list of explanations for any gap, which is exactly the ambiguity this vendoring removes. Each
file names its origin at the top; a behavioural change to any of them is documented in that file.

The recipe, for reference (their `ablation5` config):

    2000 epochs, early stop 800   AdamW lr 1e-3, weight decay 1e-3, cosine
    label smoothing 0.2           class weights on
    gradient clipping 0.5         dropout 0.3, batch 64
    3 spatial + 3 temporal augmentations, flip allowed
    NO anatomical normalisation — raw [0, 1] image coordinates, centred by subtracting 0.5
    native frame rate, random 50-frame crop
    the three frame filters: visible hands, invalid frames, motion

Two of those are where our version went wrong in a way worth remembering. Hip-centring and
shoulder-scaling removes absolute position and body size, and location is a phonological feature of a
sign. And resampling every clip to a fixed 64 frames time-warps away the natural speed, which on a
project about movement is close to self-defeating.

`import playbackward` still works with numpy alone: torch is imported inside these modules' own functions or
at their module scope, and nothing here is imported by `playbackward/__init__.py`.
"""
