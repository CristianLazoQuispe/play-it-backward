#!/usr/bin/env python3
"""Top-k, MRR and calibration of two arms on the same clips, under the four orderings.

    python scripts/eval/eval_topk.py --split test --json $PIB_OUTPUT_ROOT/probe/topk_2731_test.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from playbackward.evaluation.blindness import mcnemar_exact  # noqa: E402
from playbackward.evaluation.dumps import RUNS_SLR, resolve_stem  # noqa: E402
from playbackward.evaluation.metrics import (  # noqa: E402
    expected_calibration_error,
    macro_f1,
    mean_max_confidence,
    mean_reciprocal_rank,
    predictive_entropy,
    top_k_accuracy,
)

log = logging.getLogger("eval_topk")
KS = (1, 5, 10, 20)
PASSES = ("forward", "reversed", "shuffled", "block_shuffled")


def in_top_k(logits: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """One boolean per clip: the true class is among the k highest logits."""
    top = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    return (top == labels[:, None]).any(axis=1)


def score(logits: np.ndarray, labels: np.ndarray, forward_top: np.ndarray | None = None) -> dict[str, float]:
    """Top-k, MRR, macro-F1 and calibration of one pass. With `forward_top` (the forward argmax of the same
    run) it also reads `same_top1_rate`: the share of clips whose answer under this pass is the forward
    answer -- the term of direction specificity, computed as the trainers do."""
    out = {f"top{k}": top_k_accuracy(logits, labels, k) for k in KS}
    out.update(mrr=mean_reciprocal_rank(logits, labels), macro_f1=macro_f1(logits, labels),
               confidence=mean_max_confidence(logits), entropy=predictive_entropy(logits),
               ece=expected_calibration_error(logits, labels))
    if forward_top is not None:
        out["same_top1_rate"] = float((logits.argmax(1) == forward_top).mean())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", default="M0")
    parser.add_argument("--treatment", default="M4s")
    parser.add_argument("--seeds", default="379,500,42")
    parser.add_argument("--model", default="signert")
    parser.add_argument("--control-model", default=None,
                        help="the control's model token when it differs from --model (the published "
                             "I3D, `official`, beside a treatment under another --model); default: --model")
    parser.add_argument("--dataset", default="ASLCitizen2731")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--tag", default="",
                        help="the run's --tag, concatenated onto the stem with NO separator, as "
                             "both trainers build it. Comma-separated candidates are tried in "
                             "order. Without it a tagged run reads as MISSING.")
    parser.add_argument("--runs-dir", type=Path,
                        help="where the dumps are; defaults to the pose run directory")
    args = parser.parse_args(argv)
    tags = args.tag.split(",")
    runs_dir = args.runs_dir or RUNS_SLR
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seeds = [int(s) for s in args.seeds.split(",")]

    loaded: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    model_of = {args.control: args.control_model or args.model, args.treatment: args.model}
    for arm in (args.control, args.treatment):
        loaded[arm] = {}
        for seed in seeds:
            _, dumps = resolve_stem(arm, model_of[arm], args.dataset, seed, tags, args.split, runs_dir)
            loaded[arm][seed] = {k: np.load(p) for k, p in dumps.items()}

    dump_key = {"forward": "forward", "reversed": "reversed", "shuffled": "shuffled",
                "block_shuffled": "block"}
    per_run = {arm: {seed: {p: score(d[dump_key[p]], d["labels"],
                                     None if p == "forward" else d["forward"].argmax(1))
                            for p in PASSES}
                     for seed, d in runs.items()} for arm, runs in loaded.items()}
    names = list(next(iter(per_run[args.control].values()))["reversed"])
    # `ddof=1` needs at least two seeds. With one it returns nan, which lands in the JSON as a
    # literal `NaN` that a strict parser rejects.
    def spread(values):
        return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    summary = {arm: {p: {n: (float(np.mean([per_run[arm][s][p][n] for s in seeds])),
                             spread([per_run[arm][s][p][n] for s in seeds]))
                         for n in names if n in per_run[arm][seeds[0]][p]}
                     for p in PASSES} for arm in per_run}
    mcnemar = {p: {f"top{k}": {f"seed{s}": mcnemar_exact(
        in_top_k(loaded[args.treatment][s][dump_key[p]], loaded[args.treatment][s]["labels"], k),
        in_top_k(loaded[args.control][s][dump_key[p]], loaded[args.control][s]["labels"], k))
        for s in seeds} for k in KS} for p in PASSES}

    n = len(loaded[args.control][seeds[0]]["labels"])
    log.info("%s split of %s, %d clips, %d seeds per arm, mean +- sample sd\n",
             args.split, args.dataset, n, len(seeds))
    for p in PASSES:
        log.info(f"[{p}]" + " " * 8 + "".join(f"{nm:>15s}" for nm in names))
        for arm in (args.control, args.treatment):
            log.info(f"  {arm:<11s}" + "".join(f"{summary[arm][p][nm][0]:15.4f}" if nm in summary[arm][p]
                                              else f"{'':>15s}" for nm in names))
            log.info(f"  {'  +-':<11s}" + "".join(f"{summary[arm][p][nm][1]:15.4f}" if nm in summary[arm][p]
                                                 else f"{'':>15s}" for nm in names))
        for k in KS:
            ps = ", ".join(f"seed{s} b={m['b']} c={m['c']} p={m['p_two_sided']:.2g}"
                           for s, m in ((s, mcnemar[p][f'top{k}'][f'seed{s}']) for s in seeds))
            log.info("  McNemar top%-2d %s vs %s: %s", k, args.treatment, args.control, ps)
        log.info("")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"split": args.split, "dataset": args.dataset, "n_clips": n,
                                         "per_run": per_run, "summary": summary,
                                         "mcnemar_within_seed": mcnemar}, indent=2))
        log.info("wrote %s", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
