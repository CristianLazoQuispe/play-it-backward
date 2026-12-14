# Documentation

The repository [README](../README.md) is the overview. Everything else lives here.

```text
docs/
├── guide/                      how to use the repository
│   ├── installation.md         environment, extras, the two path variables
│   ├── reproduce.md            ASL-Citizen → pose → checkpoints → tables → retraining
│   └── evaluating_a_model.md   score your own recognizer under the reversal test
├── paper/                      what the paper measured, and how
│   ├── protocol.md             the rules every number was produced under
│   ├── results.md              every table of the paper and the findings
│   └── experiments.md          every run: settings, names, seeds, published files
└── repo/
    └── layout.md               folders, and repository names vs. paper names
```

| I want to… | read |
|---|---|
| try a model on a video, no install | the [demo Space](https://huggingface.co/spaces/CristianLazoQuispe/play-it-backward) |
| ask one checkpoint about one clip and its reverse | [`inference/README.md`](../inference/README.md) |
| install the package and run the tests | [guide/installation.md](guide/installation.md) |
| regenerate the paper's tables | [guide/reproduce.md](guide/reproduce.md) |
| put my model in the main reversal table | [guide/evaluating_a_model.md](guide/evaluating_a_model.md) |
| understand the test and its controls | [paper/protocol.md](paper/protocol.md) |
| see every number | [paper/results.md](paper/results.md) |
| find a run, a checkpoint or a seed | [paper/experiments.md](paper/experiments.md) |
| use ASL-Citizen-Rev38 | [`data/pairs/README.md`](../data/pairs/README.md) and the [dataset card](https://huggingface.co/datasets/CristianLazoQuispe/ASL-Citizen-Rev38) |
| find my way around the code | [repo/layout.md](repo/layout.md), [`scripts/README.md`](../scripts/README.md) |
| rebuild the project page | [`website/README.md`](../website/README.md) |
