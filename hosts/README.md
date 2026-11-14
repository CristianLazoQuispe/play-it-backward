# hosts/

Pose hosts that live in their own folder, outside the vendored backbones of `src/playbackward/models/slr/`.
`scripts/train/train_slr.py` finds a host by its `adapter.py` and trains it with the shared loop: the
same four arms, reversal, recipe and dump format as every other pose host, so a row of the tables
means the same thing on every host.

| folder | model | licence | sees order through |
|---|---|---|---|
| `stgcn/` | ST-GCN of ASL-Citizen (Yan et al., AAAI 2018, as trained by Desai et al., NeurIPS 2023 D&B) on the 96-point layout, trained from scratch | MIT (imports `microsoft/ASL-citizen-code`, nothing copied) | temporal convolutions |

The published ST-GCN checkpoint reported in the paper is read by
`scripts/eval/eval_external_checkpoint.py`, not by this folder; `hosts/stgcn/` is the same architecture
trained here on the 96-point whole-body pose (RTMPose/RTMW, the pose released with WholeBodyPose), provided for completeness. Building it needs the asset `asl_citizen_code`
(`configs/assets.yaml`) under `$PIB_DATA_ROOT/cache/sota/asl_citizen_code`; without it the tests
that build it are skipped.

## The contract

```
hosts/<name>/
  adapter.py  build(num_classes, dropout) -> nn.Module with forward(x [N, T, 192], padding_mask [N, T])
              -> logits, or (logits, feature [N, D]) with return_feat=True. It maps points96 to the
              model's input and owns any fixed-length window.
  model.py    (optional) the architecture, copied from its repository at a pinned commit; the header
              names the source, licence, commit and every change. Not linted.
  train.sh    ARM SEED CORPUS GPU: scripts/train/train_slr.py --model <name>
  infer.sh    SEED GPU: the test read, scripts/eval/probe_blindness.py --dump-logits
```

What every host must pass (`tests/test_encoders.py`, parametrised over every `--model`): it builds
and returns logits; a clip's logits do not depend on how far it is padded; a clip scores the same
alone and among batch-mates; eval is deterministic; the trainer gets one feature vector per clip; the
logits move under reversal and under the shuffle. Any frame subsampling must be its own mirror
(`playbackward.preprocessing.reversal_torch.symmetric_indices`, `tests/test_hosts.py`), so the reverse
negative carries no edge cue.

```bash
PY=python hosts/stgcn/train.sh M4s 379 asl2731 0     # one matrix-style cell
PY=python hosts/stgcn/infer.sh 379 0                 # the test read, once per checkpoint
```
