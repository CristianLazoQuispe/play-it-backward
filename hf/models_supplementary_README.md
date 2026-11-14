# supplementary/: not reported in the paper

Everything in this folder is **not reported in the paper**. These are extra runs and readouts from
the same recipes as the paper's checkpoints. They are released so that the paper's runs can be read
alongside the other seeds and probes trained with them. No table, figure or number in the paper is
computed from these files. The checkpoints the paper prints are at the top level of this
repository.

```
supplementary/pose_aslcitizen2731/pocketsign/     PocketSign, 2,731 glosses, 4 arms x seeds 500 and 42
supplementary/pose_aslcitizen2731/{tgcn,gcn_bert}/ TGCN and GCN-BERT CE (reference), seed 500
supplementary/video_aslcitizen2731/videomae_base/  VideoMAE-B, 4 arms x seeds 500 and 42
supplementary/results/runs_slr/ results/runs_video/ the run records of the checkpoints above
supplementary/results/probe/                       topk_* readouts of the seed-500/42 runs, and the
                                                   blindness_* order-sensitivity probes of
                                                   released recipes
supplementary/results/test_read/<read>/summary.csv one-time test reads, kept as they were logged
```

Notes:

- The seed-42 PocketSign runs at 2,731 glosses were trained but never read on the test split.
- The `test_read` summaries also list exploratory recipes whose checkpoints are not released, for
  example `_sx3nf`, `_border_bnfix`, `kaggle*` or `openhands_bert`. These rows are kept as logged.
- `results/probe/blindness_2731_test_rerun.json` uses the earlier arm codes `B0`, `B2`, `B4s` and
  `B13` of a legacy PocketSign family. Its checkpoints are not released.
- Two kinds of runs are not released at all, as checkpoints or as readouts:
  - SPOTER at 2,731 glosses, whose seed-379 CE run collapsed (validation top-1 0.08). The paper
    reports SPOTER only on the 100-gloss vocabularies.
  - The TGCN and GCN-BERT auxiliary arms trained before the BatchNorm fix. Every auxiliary arm of
    these two hosts released here comes from the BatchNorm-fixed re-run (`_bnfix`). Rows of the
    pre-fix runs were removed from the `test_read` summaries.

Every file is listed in the top-level `MANIFEST.csv`, with `paper_table` set to
`supplementary (not reported in the paper)`. To fetch these files with the code repository, run
`python scripts/download_checkpoints.py --table supplementary`.
