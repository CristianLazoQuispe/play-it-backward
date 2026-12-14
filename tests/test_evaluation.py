"""The readers: the reversal-pair statistic the headline claim is read from, the even/odd
decomposition of reversal blindness, the two metrics the tables use, the probe's dump names and the
certified pair instrument.

The load-bearing test is `test_rho_reproduces_the_flip_rate_exactly`: `mean(rho > 1)` is an
IDENTITY with the measured `1 - same_top1_rate`, not an estimate of it. If it ever stops being one,
every routing number computed from it is void.
"""

from __future__ import annotations

from collections import Counter

import build_pairs_final  # noqa: E402
import eval_topk  # noqa: E402
import numpy as np
import probe_blindness  # noqa: E402
import pytest
from conftest import REPO_ROOT

from playbackward.evaluation.blindness import (  # noqa: E402
    keeps_forward_answer_under_amplification,
    margin_deficit_ratio,
    mcnemar_exact,
    odd_energy_fraction,
    routing_report,
)
from playbackward.evaluation.dumps import dump_paths  # noqa: E402
from playbackward.evaluation.metrics import expected_calibration_error, top_k_accuracy  # noqa: E402
from playbackward.evaluation.pairs import (  # noqa: E402
    chiral_accuracy,
    chiral_groups,
    mate_rank,
    mate_top1,
    pair_both_ways,
    pair_restricted_accuracy,
    paired_bootstrap,
)

# --------------------------------------------------------------------------------------------
# Chiral accuracy of a fine-tuned CiA host: one binary problem per group, read off the logits.
# --------------------------------------------------------------------------------------------

def test_chiral_accuracy_reads_one_binary_problem_per_group():
    """Right within the group scores 1, the polarities swapped score 0, a tie scores 0.5, and a
    class outside the group dominating every row changes nothing -- the decision is restricted."""
    classes = ["g1:0", "g1:1", "g2:0", "g2:1"]
    labels = np.array([0, 1, 2, 3, 0, 1])
    assert chiral_groups(classes) == {"g1": (0, 1), "g2": (2, 3)}
    right = np.eye(4)[labels]
    got = chiral_accuracy(right, labels, classes, resamples=100)
    assert got["per_group"] == {"g1": 1.0, "g2": 1.0} and got["mean"] == 1.0
    assert got["n_groups"] == 2 and got["ci95"] == [1.0, 1.0] and got["skipped"] == []
    swapped = right[:, [1, 0, 3, 2]]
    assert chiral_accuracy(swapped, labels, classes, resamples=100)["per_group"] == {"g1": 0.0, "g2": 0.0}
    ties = np.zeros((6, 4))
    assert chiral_accuracy(ties, labels, classes, resamples=100)["mean"] == 0.5
    dominated = right.copy()
    dominated[:, 3] = 10.0     # every row would argmax to g2:1 over the whole vocabulary
    assert chiral_accuracy(dominated, labels, classes, resamples=100)["per_group"]["g1"] == 1.0
    half = chiral_accuracy(np.eye(4)[[0, 0, 1, 1]], np.array([0, 1, 0, 1]), classes, resamples=100)
    assert half["per_group"] == {"g1": 0.5} and half["skipped"] == ["g2"] and half["n_groups"] == 1
    with pytest.raises(ValueError, match="one polarity"):
        chiral_groups(["g1:0", "g2:0", "g2:1"])
    with pytest.raises(ValueError):
        chiral_groups(["g1:0", "g1:1", "GLOSS"])
    with pytest.raises(ValueError, match="no chiral group"):
        chiral_accuracy(np.zeros((1, 4)), np.array([7]), classes, resamples=10)


# --------------------------------------------------------------------------------------------
# Reversal pairs: does the reversed clip of A answer B, over the whole vocabulary?
# --------------------------------------------------------------------------------------------

def test_the_mate_statistics_rank_over_every_class_and_read_both_directions():
    """Rank 1 only when the mate strictly beats everything (a constant row is the last rank), a
    mis-indexed vocabulary flips the answer, and `pair_both_ways` scores clips of A toward B then
    clips of B toward A."""
    logits = np.array([[1.0, 3.0, 2.0], [3.0, 1.0, 2.0], [2.0, 2.0, 2.0]])
    labels = np.array([0, 0, 0])
    assert list(mate_rank(logits, labels, source=0, mate=1)) == [1, 3, 3]
    assert list(mate_top1(logits, labels, source=0, mate=1)) == [True, False, False]
    assert not mate_top1(logits[:1], labels[:1], 0, 2).any()

    pair_labels = np.array([0, 0, 1, 1, 2])            # 0 and 1 are the pair, 2 a distractor
    forward = np.array([[3.0, 1.0, 0.0], [3.0, 1.0, 0.0], [1.0, 3.0, 0.0], [1.0, 3.0, 0.0],
                        [0.0, 0.0, 3.0]])
    assert list(pair_both_ways(mate_rank, forward, pair_labels, 0, 1)) == [2, 2, 2, 2]
    assert pair_both_ways(mate_top1, forward[:, [1, 0, 2]], pair_labels, 0, 1).all()
    acc, n = pair_restricted_accuracy(np.array([[1.0, 0.0, 9.0], [0.0, 1.0, 9.0]]), np.array([0, 1]), 0, 1)
    assert acc == 1.0 and n == 2                       # a third class dominating does not matter
    acc, n = pair_restricted_accuracy(np.zeros((2, 3)), np.array([0, 0]), 1, 2)
    assert np.isnan(acc) and n == 0                    # no evidence is not the same as being wrong


def test_the_paired_bootstrap_separates_a_real_difference_from_none():
    out = paired_bootstrap(np.full(60, 0.50), np.full(60, 0.70), n=500, seed=1)
    assert out["delta"] == pytest.approx(0.20) and out["excludes_zero"]
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, 0.1, 200)
    assert not paired_bootstrap(a, a + rng.normal(0, 0.1, 200), n=500, seed=1)["excludes_zero"]
    with pytest.raises(ValueError, match="same pairs"):
        paired_bootstrap(np.zeros(5), np.zeros(6))


def test_mcnemar_reads_only_the_discordant_clips():
    """Eight discordant clips at 6:2 is the actual B4s-vs-B2 situation: not significant."""
    a = np.array([True] * 6 + [False] * 2)
    b = np.array([False] * 6 + [True] * 2)
    assert mcnemar_exact(a, b)["n_discordant"] == 8
    assert mcnemar_exact(a, b)["p_two_sided"] > 0.05
    a = np.array([True] * 21 + [False] * 7)
    b = np.array([False] * 21 + [True] * 7)
    assert mcnemar_exact(a, b)["p_two_sided"] < 0.05
    assert mcnemar_exact(a, a)["p_two_sided"] == 1.0


# --------------------------------------------------------------------------------------------
# The even/odd decomposition.
# --------------------------------------------------------------------------------------------

def pair(n=200, k=50, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, k)), rng.normal(size=(n, k))


def test_rho_reproduces_the_flip_rate_exactly():
    """The sanity check the probe script runs against every real checkpoint. A softmax is
    shift-invariant, so the decomposition is too."""
    for seed in range(5):
        lo, lr = pair(seed=seed)
        assert np.array_equal(margin_deficit_ratio(lo, lr) > 1.0, lo.argmax(1) != lr.argmax(1))
    lo, lr = pair()
    shift = np.random.default_rng(1).normal(size=(lo.shape[0], 1))
    assert np.allclose(margin_deficit_ratio(lo, lr), margin_deficit_ratio(lo + shift, lr + shift))
    curve = keeps_forward_answer_under_amplification(margin_deficit_ratio(lo, lr), (1, 2, 5, 30))
    assert curve[1.0] == pytest.approx(float((lo.argmax(1) == lr.argmax(1)).mean()))
    values = [curve[float(k)] for k in (1, 2, 5, 30)]
    assert values == sorted(values, reverse=True)


def test_the_odd_energy_fraction_reads_zero_on_identical_views_and_one_on_opposite_ones():
    a, _ = pair()
    assert odd_energy_fraction(a, a).max() < 1e-9
    assert odd_energy_fraction(a, -a).min() > 1 - 1e-9


def test_routing_report_flags_a_classifier_that_discards_order():
    """A CLS that is half odd, read out by a projection that keeps only the even half."""
    rng = np.random.default_rng(7)
    e, o = rng.normal(size=(128, 16)), rng.normal(size=(128, 16))
    keep_even = np.zeros((16, 8))
    keep_even[:8, :8] = np.eye(8)
    r = routing_report((e + o * 0.01) @ keep_even, (e - o * 0.01) @ keep_even, cls=e + o, rev_cls=e - o)
    assert r["cls_odd_energy_fraction"] > 0.3
    assert r["transfer_logit_over_cls"] < 0.1 and r["routing_gain"] < 0.3


# --------------------------------------------------------------------------------------------
# The two metrics the tables use.
# --------------------------------------------------------------------------------------------

def test_top_k_and_calibration_error_read_as_defined():
    logits = np.array([[3.0, 2.0, 1.0], [2.0, 3.0, 1.0], [1.0, 2.0, 3.0]])   # true 0 at ranks 1, 2, 3
    labels = np.array([0, 0, 0])
    assert [top_k_accuracy(logits, labels, k) for k in (1, 2, 3)] == pytest.approx([1 / 3, 2 / 3, 1.0])
    sharp = np.full((4, 10), -50.0)
    sharp[:, 3] = 50.0
    assert expected_calibration_error(sharp, np.full(4, 3)) == pytest.approx(0.0, abs=1e-6)
    assert expected_calibration_error(sharp, np.full(4, 5)) == pytest.approx(1.0, abs=1e-6)
    calibrated = np.log(np.array([[0.5, 0.5]] * 4))
    assert expected_calibration_error(calibrated, np.array([0, 0, 1, 1])) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------------------------
# The probe's dumps use the names every reader opens and can never name a trainer dump.
# --------------------------------------------------------------------------------------------

def test_the_topk_reader_scores_the_same_answer_rate_against_the_forward_pass():
    """`same_top1_rate` under a pass is the share of clips that keep the forward answer -- the term
    of direction specificity, read exactly as the trainers compute it -- and the forward pass has
    none, since it would be 1 by construction."""
    labels = np.array([0, 1, 2, 0])
    forward = np.array([[3, 0, 0], [0, 3, 0], [0, 0, 3], [0, 3, 0]], dtype=np.float32)
    reversed_ = np.array([[3, 0, 0], [3, 0, 0], [0, 0, 3], [0, 3, 0]], dtype=np.float32)
    top = forward.argmax(1)
    assert "same_top1_rate" not in eval_topk.score(forward, labels)
    s = eval_topk.score(reversed_, labels, top)
    assert s["same_top1_rate"] == pytest.approx(0.75) and s["top1"] == pytest.approx(0.5)


def test_a_cia_class_is_read_at_three_levels_and_the_verb_level_pools_the_nouns():
    """Two verb pairs x two nouns = 8 classes. A model that knows the verb and its direction but
    confuses the noun is wrong at the class level and right at the verb and chiral levels; played
    backwards, a model that reads the arrow answers the OPPOSITE verb."""
    from playbackward.evaluation.pairs import level_accuracies

    verbs = {"g_door": ("close", "open"), "g_box": ("close", "open"),
             "g_cup": ("put", "take"), "g_bag": ("put", "take")}
    classes = sorted(f"{g}:{p}" for g in verbs for p in (0, 1))
    idx = {c: i for i, c in enumerate(classes)}
    labels = np.array([idx["g_door:1"], idx["g_cup:0"], idx["g_box:0"], idx["g_bag:1"]])
    logits = np.full((4, 8), -5.0, dtype=np.float32)
    # right verb and direction, WRONG noun on every clip: open box, put bag, close door, take cup
    for row, wrong in enumerate(("g_box:1", "g_bag:0", "g_door:0", "g_cup:1")):
        logits[row, idx[wrong]] = 5.0
        logits[row, labels[row]] = 1.0          # the true class still beats its own mate
    got = level_accuracies(logits, labels, classes, verbs)
    assert (got["n_way"], got["verb"], got["chiral"]) == (0.0, 1.0, 1.0)
    assert (got["n_classes"], got["n_verbs"], got["verb_opposite"]) == (8, 4, 0.0)

    flipped = np.full((4, 8), -5.0, dtype=np.float32)      # the reversed clip: the mate answers
    for row, lab in enumerate(labels):
        group, _, pol = classes[lab].rpartition(":")
        flipped[row, idx[f"{group}:{1 - int(pol)}"]] = 5.0
    got = level_accuracies(flipped, labels, classes, verbs)
    assert (got["verb"], got["verb_opposite"], got["chiral"]) == (0.0, 1.0, 0.0)


def test_the_probe_dumps_are_the_readers_names_and_never_the_trainers(tmp_path, monkeypatch):
    """`dump_paths` is what eval_topk and eval_visual_pairs resolve through; the `probe_` marker
    makes a collision with `train_slr.py`'s val dumps impossible by construction; a repeated probe
    run is an error, not a replacement, and leaves no partial write."""
    rng = np.random.default_rng(379)
    views = {"logits": rng.normal(size=(4, 3)).astype(np.float32),
             "rev_logits": rng.normal(size=(4, 3)).astype(np.float32),
             "block_logits": rng.normal(size=(4, 3)).astype(np.float32), "labels": np.array([0, 1, 2, 0])}
    for seed in probe_blindness.SHUFFLE_SEEDS:
        views[f"shuf_logits_{seed}"] = rng.normal(size=(4, 3)).astype(np.float32)
    monkeypatch.setattr(probe_blindness, "RUNS", tmp_path)

    stem = "B4s_signert_ASLCitizen2731_seed379"
    written = {p.name for p in probe_blindness.dump_views(stem, "test", views)}
    assert written == {p.name for p in dump_paths(stem, "test", tmp_path).values()}
    dumped = np.load(tmp_path / f"{stem}_test_shuf_logits.npy")
    assert np.array_equal(dumped, views[f"shuf_logits_{probe_blindness.SHUFFLE_SEEDS[0]}"])

    trainer_names = [f"{stem}_val_logits.npy", f"{stem}_rev_logits.npy", f"{stem}_shuf_logits.npy",
                     f"{stem}_val_labels.npy"]
    original = np.arange(12, dtype=np.float32).reshape(4, 3)
    for name in trainer_names:
        np.save(tmp_path / name, original)
    written = {p.name for p in probe_blindness.dump_views(stem, "val", views)}
    assert not (written & set(trainer_names))
    assert all(np.array_equal(np.load(tmp_path / n), original) for n in trainer_names)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        probe_blindness.dump_views(stem, "val", views)


def test_the_readers_resolve_five_dumps_and_the_instrument_filters_by_stratum(tmp_path):
    """Every trainer writes the block-shuffle dump; a run without it is incomplete, not
    "uniform only". The primary contrast reads the Exact stratum (19 pairs, all scored); `almost`
    is 19 and not scored."""
    from playbackward.evaluation.dumps import read_pairs, resolve_stem

    stem = "B4s_signert_ASLCitizen2731_seed379_rerun"
    names = {p.name for p in dump_paths(stem, "test", tmp_path).values()}
    assert names == {f"B4s_signert_ASLCitizen2731_seed379_rerun_test_{k}.npy"
                     for k in ("logits", "rev_logits", "shuf_logits", "blockshuf_logits", "labels")}
    for name in names - {"B4s_signert_ASLCitizen2731_seed379_rerun_test_blockshuf_logits.npy"}:
        np.save(tmp_path / name, np.zeros((2, 3)))
    with pytest.raises(FileNotFoundError, match="no complete dump set"):
        resolve_stem("B4s", "signert", "ASLCitizen2731", 379, ["_rerun"], "test", tmp_path)

    csv_path = REPO_ROOT / "configs" / "asl" / "pairs_certified.csv"
    rows = [r for r in __import__("csv").DictReader(
        ln for ln in csv_path.read_text().splitlines() if not ln.startswith("#"))]
    glosses = sorted({r["gloss_a"] for r in rows} | {r["gloss_b"] for r in rows})
    vocab = {g.upper(): i for i, g in enumerate(glosses)}
    assert len(read_pairs(csv_path, vocab)) == 38
    assert len(read_pairs(csv_path, vocab, stratum="exact")) == 19
    assert len(read_pairs(csv_path, vocab, stratum="exact", scored_only=True)) == 19
    assert len(read_pairs(csv_path, vocab, stratum="almost", scored_only=True)) == 0


def test_the_pair_reader_scores_the_block_shuffle_as_its_own_column(tmp_path):
    """`mate_top1_block_shuffled` comes from the block dump and nothing else: a reversed clip that
    answers the mate and a block-shuffled one that keeps its answer is the thesis in one pair."""
    import eval_visual_pairs

    labels = np.array([0, 0, 1, 1, 2])
    keep = np.eye(3)[labels] * 3.0                       # forward: every clip answers its own gloss
    mate = np.eye(3)[[1, 1, 0, 0, 2]] * 3.0              # the pair crosses over
    dumps = {}
    for key, arr in (("forward", keep), ("reversed", mate), ("shuffled", mate), ("block", keep)):
        np.save(tmp_path / f"{key}.npy", arr)
        dumps[key] = tmp_path / f"{key}.npy"
    np.save(tmp_path / "labels.npy", labels)
    dumps["labels"] = tmp_path / "labels.npy"
    out = eval_visual_pairs.score_run(dumps, [("A", "B")], {"A": 0, "B": 1})["per_pair"][0]
    assert out["mate_top1_reversed"] == 1.0 and out["mate_top1_shuffled"] == 1.0
    assert out["mate_top1_block_shuffled"] == 0.0


def test_the_pair_reader_scores_each_perturbed_view_against_the_original_label(tmp_path):
    """`top1_reversed` and `top1_block_shuffled` read their own dump against the clip's own label:
    a reversed clip that answers the mate scores 0, a block-shuffled one that keeps its answer 1,
    and the clip of gloss C, outside the pair, does not count."""
    import eval_visual_pairs

    labels = np.array([0, 0, 1, 1, 2])
    keep = np.eye(3)[labels] * 3.0
    mate = np.eye(3)[[1, 0, 0, 0, 2]] * 3.0              # three of the four pair clips cross over
    dumps = {}
    for key, arr in (("forward", keep), ("reversed", mate), ("shuffled", keep), ("block", keep)):
        np.save(tmp_path / f"{key}.npy", arr)
        dumps[key] = tmp_path / f"{key}.npy"
    np.save(tmp_path / "labels.npy", labels)
    dumps["labels"] = tmp_path / "labels.npy"
    out = eval_visual_pairs.score_run(dumps, [("A", "B")], {"A": 0, "B": 1})["per_pair"][0]
    assert out["top1_reversed"] == 0.25
    assert out["top1_block_shuffled"] == 1.0


# --------------------------------------------------------------------------------------------
# The certified pair instrument reads exactly as released.
# --------------------------------------------------------------------------------------------

HEADER = ("#,par,par,Simetria en el tiempo,par,Simetria en el tiempo,acuerdo A→B,acuerdo B→A,"
          "Tipo de Par Inicial,Feedback Larry,Pair Type after Feedback")


def write_final(path, rows):
    lines = [",,,,,,,,,,", HEADER] + [",".join(f'"{c}"' if "," in c else c for c in r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sheet(path, rows):
    head = "#,par,par,Simetria en el tiempo,par,Simetria en el tiempo,acuerdo A→B,acuerdo B→A,Tipo de Par,"
    path.write_text("\n".join([",,,,,,,,,", ",,,,,,,,,", head] + [",".join(r) for r in rows]) + "\n",
                    encoding="utf-8")


def test_the_instruments_derived_fields_dropped_rows_and_refusal_of_a_changed_file(tmp_path, monkeypatch):
    """Every Exact pair is scored (a symmetric side is only described), a changed grade is the
    reviewer's, the dropped rows carry the reviewer's own reason, and a sheet whose counts moved is
    refused."""
    m = build_pairs_final
    final, sheet = tmp_path / "final.csv", tmp_path / "sheet.csv"
    write_final(final, [
        ["1", "A / B", "A", "No", "B", "No", "3/3", "3/3", "Exact Pair", "agree", "Exact Pair"],
        ["2", "C / D", "C", "Simetrico", "D", "No", "2/3", "3/3", "Almost Exact Pair",
         "Should be Extact Pair, we sign C differently than the signer", "Exact Pair"],
        ["3", "E / F ⚠️", "E", "No", "F ⚠️", "Casi", "3/3", "3/3", "Exact Pair", "different handshape",
         "Almost Exact Pair"],
    ])
    write_sheet(sheet, [
        ["1", "A / B", "A", "No", "B", "No", "3/3", "3/3", "Par Exacto", ""],
        ["2", "C / D", "C", "Simetrico", "D", "No", "2/3", "3/3", "Par Casi Exacto", ""],
        ["3", "E / F ⚠️", "E", "No", "F ⚠️", "Casi", "3/3", "3/3", "Par Exacto", ""],
        ["4", "G / H", "G", "No", "H", "No", "3/3", "3/3", "Par Exacto", ""],
        ["5", "I / J", "I", "No", "J", "No", "3/3", "3/3", "No", "Posiblemente no son pares"],
    ])
    reasons = tmp_path / "reasons.csv"
    reasons.write_text("source_row,drop_reason\n4,different movement\n", encoding="utf-8")
    monkeypatch.setattr(m, "DROP_REASONS_CSV", reasons)
    monkeypatch.setattr(m, "EXPECTED", {"pairs": 3, "exact": 2, "almost": 1, "changed": 2,
                                        "symmetric_side": 1, "glosses": 6, "dropped": 1})
    sheet50 = m.read_sheet50(sheet)
    assert set(sheet50) == {1, 2, 3, 4}, "the `No` row is not a graded pair"
    rows, dropped = m.finish(m.read_final(final), sheet50, Counter({"A": 5, "B": 7}))
    by = {r["gloss_a"]: r for r in rows}
    assert by["A"]["scored"] == 1 and by["A"]["n_test_clips_a"] == 5 and by["A"]["n_test_clips_b"] == 7
    assert by["C"]["scored"] == 1 and by["C"]["symmetric_side"] and by["C"]["grade_changed"]
    assert by["C"]["validator_dialect_note"] is True and by["C"]["grade_final"] == "exact"
    assert by["E"]["flag"] == "F" and by["E"]["flag_reason"] == "unrecorded" and by["E"]["gloss_b"] == "F"
    assert by["E"]["grade_changed"] and by["E"]["stratum"] == "almost"
    assert dropped == [{"source_row": 4, "gloss_a": "G", "gloss_b": "H", "grade_annotators": "exact",
                        "drop_reason": "different movement"}]

    monkeypatch.setattr(m, "EXPECTED", {"pairs": 38})
    with pytest.raises(ValueError, match="no longer reads"):
        m.finish(m.read_final(final), sheet50, None)


@pytest.mark.assets
def test_the_real_instrument_meets_the_contract():
    m = build_pairs_final
    rows, dropped = m.finish(m.read_final(m.FINAL), m.read_sheet50(m.SHEET50), None)
    assert len(rows) == 38 and len(dropped) == 12
    assert {r["gloss_a"] for r in rows if r["symmetric_side"]} == {"ERUPT1", "CANNOT"}


def test_the_outcome_decomposition_says_where_the_reversed_clip_goes_and_sums_to_one(tmp_path):
    """`--outcomes` splits the reversed clips of a pair into mate / keeps the original sign / other,
    from both sides of the pair, and the three shares sum to one; the mate share is the pair's
    `mate_top1_reversed`, so the objective-by-model figure and the main reversal table read the same
    number."""
    import eval_visual_pairs

    labels = np.array([0, 0, 1, 1, 2])
    keep = np.eye(3)[labels] * 3.0
    cross = np.eye(3)[[1, 0, 0, 2, 2]] * 3.0        # A: mate, keeps; B: mate, other
    got = eval_visual_pairs.outcomes(cross, labels, 0, 1)
    assert got.tolist() == pytest.approx([0.5, 0.25, 0.25])
    assert eval_visual_pairs.outcomes(keep, labels, 0, 1).tolist() == [0.0, 1.0, 0.0]
    dumps = {}
    for key, arr in (("forward", keep), ("reversed", cross), ("shuffled", keep), ("block", keep)):
        np.save(tmp_path / f"{key}.npy", arr)
        dumps[key] = tmp_path / f"{key}.npy"
    np.save(tmp_path / "labels.npy", labels)
    dumps["labels"] = tmp_path / "labels.npy"
    run = eval_visual_pairs.score_run(dumps, [("A", "B")], {"A": 0, "B": 1})
    oc = run["outcomes"]
    assert oc["outcome_mate"] + oc["outcome_keeps"] + oc["outcome_other"] == pytest.approx(1.0)
    assert oc["outcome_mate"] == pytest.approx(run["per_pair"][0]["mate_top1_reversed"])
    assert oc["n"] == 4
    # forward is all-correct here: no error on the stratum, none on the split
    assert (oc["fwd_errors"], oc["fwd_errors_to_mate"]) == (0, 0)
    assert (oc["fwd_errors_split"], oc["fwd_mate_confusions_split"], oc["n_split"]) == (0, 0, 5)


def test_forward_confusions_count_the_errors_that_name_the_mate_and_only_those(tmp_path):
    """The room top-1 has to register direction: of the forward errors on the pair's clips, those
    whose argmax is the mate. An error to a third gloss is an error but not a mate confusion, and a
    clip outside the pairs is not counted at all; the split count uses every pair handed in."""
    import eval_visual_pairs

    labels = np.array([0, 0, 1, 1, 2, 3])
    pred = np.array([1, 0, 2, 1, 3, 3])          # A->B mate; A ok; B->C other; B ok; C->D mate; D ok
    forward = np.eye(4)[pred] * 3.0
    assert eval_visual_pairs.forward_confusions(forward, labels, [(0, 1)]) == (4, 2, 1)
    assert eval_visual_pairs.forward_confusions(forward, labels, [(0, 1), (2, 3)]) == (6, 3, 2)
    dumps = {}
    for key in ("forward", "reversed", "shuffled", "block"):
        np.save(tmp_path / f"{key}.npy", forward)
        dumps[key] = tmp_path / f"{key}.npy"
    np.save(tmp_path / "labels.npy", labels)
    dumps["labels"] = tmp_path / "labels.npy"
    idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    oc = eval_visual_pairs.score_run(dumps, [("A", "B")], idx, all_pairs=[("A", "B"), ("C", "D")])["outcomes"]
    assert (oc["n"], oc["fwd_errors"], oc["fwd_errors_to_mate"]) == (4, 2, 1)
    assert (oc["n_split"], oc["fwd_errors_split"], oc["fwd_mate_confusions_split"]) == (6, 3, 2)
    assert oc["n_pairs_split"] == 2


def test_the_gallery_dumper_names_the_clip_it_scored_and_never_two_of_one_signer(tmp_path):
    """The row of a cached logit array is a test clip; the gallery names that clip, takes a
    forward-correct one per gloss, one signer per row, and reads the mate from the instrument."""
    import dump_examples

    labels = np.array([0, 0, 0, 1])
    forward = np.eye(2)[[0, 1, 0, 1]] * 2.0              # rows 0 and 2 correct for gloss 0, row 1 not
    clips = ["b-A.mp4", "a-A.mp4", "c-A.mp4", "d-B.mp4"]
    signer = {"b-A.mp4": "P1", "a-A.mp4": "P2", "c-A.mp4": "P3", "d-B.mp4": "P1"}
    assert dump_examples.choose("A", 0, labels, forward, clips, signer, set()) == 0      # first by name
    assert dump_examples.choose("A", 0, labels, forward, clips, signer, {"P1"}) == 2     # signer taken
    assert dump_examples.choose("B", 1, labels, forward, clips, signer, {"P1"}) is None
    mates = dump_examples.certified_mates()
    assert mates["DEMOTE"] == {"mate": "PROMOTE", "symmetric": False}
    assert mates["ERUPT1"]["mate"] == "MISSING" and mates["ERUPT1"]["symmetric"] is True
    assert mates["MISSING"]["symmetric"] is False
    p = dump_examples.softmax(np.array([1.0, 1.0, 1.0]))
    assert p.sum() == pytest.approx(1.0) and p[0] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------------------------
# Temporally symmetric glosses: rule A (one-sided, primary), rule B (drop), both sides (submission).
# --------------------------------------------------------------------------------------------

def test_the_symmetric_rule_skips_the_symmetric_source_drops_the_pair_or_reads_both_sides():
    from playbackward.evaluation.pairs import scored_directions

    pairs = [("A", "B"), ("CANNOT", "KICK1"), ("ERUPT1", "MISSING")]
    sym = {"KICK1", "ERUPT1"}
    assert scored_directions(pairs, sym, "one-sided") == [
        (0, [("A", "B"), ("B", "A")]), (1, [("CANNOT", "KICK1")]), (2, [("MISSING", "ERUPT1")])]
    assert scored_directions(pairs, sym, "drop") == [(0, [("A", "B"), ("B", "A")])]
    assert [len(d) for _, d in scored_directions(pairs, sym, "both")] == [2, 2, 2]
    assert scored_directions([("KICK1", "ERUPT1")], sym, "one-sided") == []
    with pytest.raises(ValueError, match="unknown symmetric-gloss rule"):
        scored_directions(pairs, sym, "A")


def test_the_released_instrument_scores_442_clips_under_rule_a_and_419_under_rule_b():
    """N' of the paper, counted on the released test-split table: 467 clips both sides, 442 when the
    reversed clips of KICK1 and ERUPT1 are skipped (rule A), 419 when both pairs are dropped (rule B)."""
    import csv

    from playbackward.evaluation.dumps import read_pairs, read_symmetric, vocabulary_from_split_table
    from playbackward.evaluation.pairs import scored_directions

    table = REPO_ROOT / "data" / "splits" / "asl_citizen_test.csv"
    classes = vocabulary_from_split_table(table)
    assert len(classes) == 2731 and classes == sorted(classes)
    g2i = {g: i for i, g in enumerate(classes)}
    pairs_csv = REPO_ROOT / "configs" / "asl" / "pairs_certified.csv"
    assert read_symmetric(pairs_csv) == {"KICK1", "ERUPT1"}
    pairs = read_pairs(pairs_csv, g2i, stratum="exact")
    with table.open(newline="") as fh:
        rows = csv.DictReader(ln for ln in fh if not ln.startswith("#"))
        counts = Counter(r["gloss"].upper() for r in rows)
    clips = {rule: sum(counts[src] for _, dirs in scored_directions(pairs, {"KICK1", "ERUPT1"}, rule)
                       for src, _ in dirs) for rule in ("both", "one-sided", "drop")}
    assert clips == {"both": 467, "one-sided": 442, "drop": 419}
    assert len(scored_directions(pairs, {"KICK1", "ERUPT1"}, "drop")) == 17


def test_the_pooled_readout_scores_mate_binary_agreement_and_the_top1_bound():
    """Pooled over clips. Clips of 0 (source, mate 1) and of 1 (source, mate 0); the binary choice
    counts a tie as one half; E' is the forward errors on the scored clips, the bound 100 E' / N."""
    from playbackward.evaluation.pairs import binary_choice, pooled_reversal_scores

    assert binary_choice(np.array([[2.0, 1.0], [1.0, 1.0], [0.0, 1.0]]), 0, 1).tolist() == [1.0, 0.5, 0.0]
    labels = np.array([0, 0, 1, 1, 2])
    forward = np.eye(3)[[0, 1, 1, 1, 2]] * 3.0            # one forward error, to the mate
    reversed_ = np.eye(3)[[1, 0, 0, 2, 2]] * 3.0          # 0: mate, keeps; 1: mate, other
    reversed_[3, :2] = 1.0                                 # clip 3: a tie between the two glosses
    block = forward.copy()
    both = pooled_reversal_scores(forward, reversed_, block, labels, [(0, 1), (1, 0)], n_split=100)
    assert both["n_clips"] == 4
    assert both["fwd_top1"] == 0.75 and both["rev_mate"] == 0.5 and both["rev_top1"] == 0.25
    assert both["bin_rev_mate"] == pytest.approx((1 + 0 + 1 + 0.5) / 4)
    assert both["agree_rev"] == 0.0 and both["agree_blk"] == 1.0 and both["blk_mate"] == 0.25
    assert (both["fwd_errors"], both["bound_points"]) == (1, 1.0)
    assert both["rev_mate_hits"].tolist() == [True, False, True, False]
    one = pooled_reversal_scores(forward, reversed_, block, labels, [(0, 1)])
    assert one["n_clips"] == 2 and one["rev_mate"] == 0.5 and one["n_split"] == 5


def test_the_pair_reader_applies_the_one_sided_rule_to_a_symmetric_gloss(tmp_path):
    """B is symmetric: under rule A only the reversed clips of A are scored, toward B; the reversed
    clips of B, which keep their own answer, never count against the model."""
    import eval_visual_pairs

    labels = np.array([0, 0, 1, 1, 2])
    keep = np.eye(3)[labels] * 3.0
    rev = np.eye(3)[[1, 1, 1, 1, 2]] * 3.0               # A reverses into B; B reverses into itself
    dumps = {}
    for key, arr in (("forward", keep), ("reversed", rev), ("shuffled", keep), ("block", keep)):
        np.save(tmp_path / f"{key}.npy", arr)
        dumps[key] = tmp_path / f"{key}.npy"
    np.save(tmp_path / "labels.npy", labels)
    dumps["labels"] = tmp_path / "labels.npy"
    idx = {"A": 0, "B": 1}
    a = eval_visual_pairs.score_run(dumps, [("A", "B")], idx, symmetric={"B"}, rule="one-sided")
    assert a["pooled"]["n_clips"] == 2 and a["pooled"]["rev_mate"] == 1.0
    assert a["per_pair"][0]["mate_top1_reversed"] == 1.0 and a["per_pair"][0]["sources"] == ["A"]
    assert a["per_pair"][0]["bin_reversed_mate"] == 1.0 and a["outcomes"]["n"] == 2
    assert a["reversed_hits"].tolist() == [True, True]
    both = eval_visual_pairs.score_run(dumps, [("A", "B")], idx, symmetric={"B"}, rule="both")
    assert both["pooled"]["n_clips"] == 4 and both["pooled"]["rev_mate"] == 0.5
    with pytest.raises(ValueError, match="filter them first"):
        eval_visual_pairs.score_run(dumps, [("A", "B")], idx, symmetric={"B"}, rule="drop")
