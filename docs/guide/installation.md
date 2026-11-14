# Installation

Python ≥ 3.12.

```bash
git clone https://github.com/CristianLazoQuispe/play-it-backward.git && cd play-it-backward
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[data,train,dev,inference]'      # add ,hf to download checkpoints, ,pose to extract pose
cp .env.example .env                              # set PIB_DATA_ROOT and PIB_OUTPUT_ROOT
pytest -q -m 'not assets' && ruff check src tests scripts inference
```

`import playbackward` needs only numpy and pyyaml; torch and the rest are imported where they are used. All
machine-specific locations are two environment variables, read from `.env`:

| variable | holds | default |
|---|---|---|
| `PIB_DATA_ROOT` | ASL-Citizen, the 96-point pose HDF5s, third-party code and published checkpoints ([`data/README.md`](../../data/README.md)) | `<repo>/data/external` |
| `PIB_OUTPUT_ROOT` | checkpoints, logit dumps, run records, reader JSONs ([`outputs/README.md`](../../outputs/README.md)) | `<repo>/outputs` |

Next: [reproduce the paper](reproduce.md), or [evaluate your own model](evaluating_a_model.md).
