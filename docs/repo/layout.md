# Repository layout

| path | what it holds |
|---|---|
| [`src/playbackward/`](../../src/playbackward) | the package: preprocessing that commutes with reversal, the losses of the training objectives, the evaluation metrics, the pose backbones and data pipeline, the 96-point pose conversion |
| [`scripts/`](../../scripts) | trainers, test-split dumpers and readers, data tools, checkpoint download ([`scripts/README.md`](../../scripts/README.md)) |
| [`configs/`](../../configs) | data locations, method hyperparameters, ASL-Citizen-Rev38 (`asl/pairs_certified.csv`), the experiment matrix, the asset registry |
| [`data/`](../../data) | the test-split CSV, the 96-point layout, the source sheets of the pairs ([`data/README.md`](../../data/README.md)) |
| [`docs/`](../README.md) | the documentation: guides, the paper's protocol, results and runs, this layout |
| [`inference/`](../../inference) | load a model, feed a clip and its reverse, read both answers ([`inference/README.md`](../../inference/README.md)) |
| [`hosts/`](../../hosts) | pose hosts that live in their own folder (ST-GCN trained here) |
| [`tests/`](../../tests) | one file per invariant; no GPU and no network needed (`-m 'not assets'`) |
| [`hf/`](../../hf) | everything published to Hugging Face: Space app ([`hf/space/`](../../hf/space)), model/dataset cards ([`hf/model_card.md`](../../hf/model_card.md), [`hf/dataset_card.md`](../../hf/dataset_card.md)), upload scripts ([`hf/upload_checkpoints.py`](../../hf/upload_checkpoints.py), [`hf/upload_dataset.py`](../../hf/upload_dataset.py)) |
| [`website/`](../../website) | project page, GitHub Pages |

Repository names vs. paper names: `signert` = PocketSign, `pose_tgcn_v2` = TGCN, `gcn_bert` =
GCN-BERT, `spoter` = SPOTER, `spoter_pe` = SPOTER+PE, `bigru` = BiGRU, `videomae_base` = VideoMAE-B.
The package name `playbackward` and the arm codes in file names are historical (from the project's working
name, MG-RCL): `M0` = CE, `M4s` = + reverse negative, `M25` = + shuffle negative, `M26` = + reversal
invariance.
