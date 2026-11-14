"""The arm registries of the two trainers, and the properties that make each family an ablation.

The pose B family (B0, B2, B4s, B13) is the legacy SignERT family (a compute control, not reported
in the paper) and must keep the exact definitions it ran with. The matched family (M0, M4s, M25,
M26) exists so that exactly ONE thing differs between any two arms: the auxiliary term. Everything
the loop does around it -- four encoder passes over the same four views, one labelled cross-entropy,
BatchNorm updated by the labelled view alone, gradient accumulation that never crosses an epoch --
is held fixed, and the tests here fail if a future arm re-introduces a second variable.
"""

from __future__ import annotations

import argparse
import copy
import re

import numpy as np
import pytest
import synthetic  # tests/synthetic.py, a fixture module
import yaml
from conftest import REPO_ROOT

torch = pytest.importorskip("torch")

import train_slr  # noqa: E402
import train_video  # noqa: E402

B_FAMILY = ("B0", "B2", "B4s", "B13")
M_FAMILY = ("M0", "M4s", "M25", "M26")
VIDEO_SOURCE = (REPO_ROOT / "scripts" / "train" / "train_video.py").read_text()


# --------------------------------------------------------------------------------------------
# The pose B family: published, frozen, and its CLI defaults name the matrix corpus.
# --------------------------------------------------------------------------------------------

def test_the_pose_registry_holds_the_published_family_with_its_definitions():
    """B13 is B4s with the negative swapped and nothing else, so a result is attributable to it."""
    arms = train_slr.ARMS
    assert set(arms) == set(B_FAMILY) | set(M_FAMILY)
    assert arms["B0"]["negative"] is None and arms["B0"]["views"] == 1
    assert arms["B2"]["negative"] is None and arms["B2"]["views"] == 3
    assert arms["B4s"] == {**arms["B4s"], "views": 2, "negative": "reverse", "embed": "cls"}
    base = {k: v for k, v in arms["B4s"].items() if k != "what"}
    assert {k: v for k, v in arms["B13"].items() if k != "what"} == {**base, "negative": "shuffle"}


def pose_parser():
    """The script builds its parser inside main(); reach it by intercepting parse_args."""
    real, captured = argparse.ArgumentParser.parse_args, {}

    class Stop(Exception):
        pass

    def capture(self, argv=None, namespace=None):
        captured["parser"] = self
        raise Stop

    argparse.ArgumentParser.parse_args = capture
    try:
        train_slr.main([])
    except Stop:
        pass
    finally:
        argparse.ArgumentParser.parse_args = real
    return captured["parser"]


def test_the_pose_matched_family_is_the_video_one_and_reads_a_pooled_feature_on_every_host():
    """The port: the same four arms with the same negative and objective
    as train_video.py, all `matched`, attached to the pooled feature so no host needs a CLS; the
    loop wraps exactly the three unlabelled forwards in `batchnorm_eval` and records how they met
    BatchNorm; `features` returns one vector per clip on all four hosts, TGCN and GCN-BERT through
    the one addition made to their vendored files."""
    for arm in M_FAMILY:
        pose, video = train_slr.ARMS[arm], train_video.ARMS[arm]
        assert pose.get("matched") and pose["embed"] == "feat"
        assert (pose["negative"], pose.get("objective")) == (video["negative"], video.get("objective"))
    src = (REPO_ROOT / "scripts" / "train" / "train_slr.py").read_text()
    assert re.search(
        r"logits_v, h_v = features\(model, args_cli.model, v, masks\)\n(?:[ \t]*#.*\n)*"
        r"[ \t]*with batchnorm_eval\(model\):\n"
        r"[ \t]*h_x = unlabelled\(model, args_cli.model, inputs, masks\)\n"
        r"[ \t]*h_r = unlabelled\(model, args_cli.model, rev_v, masks\)\n"
        r"[ \t]*h_b = unlabelled\(model, args_cli.model, blk_v, masks\)\n", src)
    assert '"bn_unlabelled": "eval" if matched else None,' in src
    assert "from playbackward.losses.matched import auxiliary_weights, batchnorm_eval" in src

    torch.manual_seed(0)
    x = torch.randn(3, 50, 192)
    masks = torch.zeros(3, 50, dtype=torch.bool)
    masks[1, 40:] = True
    for name in train_slr.MODELS:
        model = train_slr.build_model(name, 7, 0.0).eval()
        logits, feat = train_slr.features(model, name, x, masks)
        assert logits.shape == (3, 7) and feat.dim() == 2 and feat.shape[0] == 3, name
        assert torch.equal(logits, model(x, masks)), f"{name}: the feature path changed the logits"
    # the checkpointed unlabelled forward gives the same feature and the same gradient as the
    # plain one from the same RNG state (SignERT's positional dropout draws even at dropout 0)
    model = train_slr.build_model("signert", 7, 0.0).train()
    x = x.clone().requires_grad_(True)
    torch.manual_seed(11)
    plain = train_slr.features(model, "signert", x, masks)[1]
    (plain ** 2).sum().backward()
    g_plain, x.grad = x.grad.clone(), None
    torch.manual_seed(11)
    ckpt = train_slr.unlabelled(model, "signert", x, masks)
    assert torch.allclose(ckpt, plain)
    (ckpt ** 2).sum().backward()
    assert torch.allclose(x.grad, g_plain)


def test_the_checkpoint_recompute_meets_batchnorm_in_eval_mode_too():
    """The checkpointed forward is recomputed during backward, after the loop's `batchnorm_eval`
    block has exited. The recompute must still see BatchNorm in eval mode, or it normalises with
    the batch's statistics, moves the running ones with the unlabelled views, and the gradient
    belongs to a different function from the forward (TGCN and GCN-BERT ran this way silently,
    SSTAN stops with a CheckpointError). Same feature, same gradient, untouched statistics."""
    batchnorm_eval = __import__("playbackward.losses.matched", fromlist=["batchnorm_eval"]).batchnorm_eval
    torch.manual_seed(0)
    x = torch.randn(4, 50, 192)
    masks = torch.zeros(4, 50, dtype=torch.bool)
    masks[1, 40:] = True
    model = train_slr.build_model("pose_tgcn_v2", 7, 0.0).train()
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d | torch.nn.BatchNorm2d)]
    assert bns, "the test needs a host with BatchNorm"
    stats = [m.running_mean.clone() for m in bns]
    x = x.requires_grad_(True)
    with batchnorm_eval(model):
        plain = train_slr.features(model, "pose_tgcn_v2", x, masks)[1]
        (plain ** 2).sum().backward()
    g_plain, x.grad = x.grad.clone(), None
    with batchnorm_eval(model):
        ckpt = train_slr.unlabelled(model, "pose_tgcn_v2", x, masks)
    (ckpt ** 2).sum().backward()
    assert torch.allclose(ckpt, plain)
    assert all(torch.equal(s, m.running_mean) for s, m in zip(stats, bns, strict=True)), \
        "the recompute moved the running statistics"
    assert torch.allclose(x.grad, g_plain, atol=1e-6)
    assert all(m.training for m in bns)


def test_the_pose_defaults_name_the_matrix_corpus_and_match_method_yaml():
    """A bare launch trains on ASLCitizen2731, and `configs/asl/method.yaml` -- which the script does
    not read -- cannot drift from the CLI defaults, or the yaml starts lying."""
    args = pose_parser().parse_args([])
    assert (args.dataset, args.num_classes, args.arm) == ("ASLCitizen2731", 2731, "B0")
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "asl" / "method.yaml").read_text())
    assert (cfg["gamma"], cfg["tau"], cfg["lambda_aux"]) == (args.gamma, args.tau, args.lambda_aux)


# --------------------------------------------------------------------------------------------
# The matched family: one variable.
# --------------------------------------------------------------------------------------------

def video_parser():
    """Same interception for train_video.py: its parser is also built inside main()."""
    real, captured = argparse.ArgumentParser.parse_args, {}

    class Stop(Exception):
        pass

    def capture(self, argv=None, namespace=None):
        captured["parser"] = self
        raise Stop

    argparse.ArgumentParser.parse_args = capture
    try:
        train_video.main([])
    except Stop:
        pass
    finally:
        argparse.ArgumentParser.parse_args = real
    return captured["parser"]


def test_the_hf_host_override_names_only_flags_the_video_cli_still_has():
    """`--size` once left the CLI while the VideoMAE override kept reading `a.size`, so every
    videomae launch died at start-up before touching a GPU.
    The flags the override rewrites are exactly the ones a card can pass."""
    args = video_parser().parse_args(["--model", "videomae_base"])
    m = re.search(r"for flag in \(([^)]*)\):\s*#?[^\n]*\n\s*if flag not in given", VIDEO_SOURCE)
    assert m, "the HF override loop is gone or has changed shape"
    flags = [f.strip().strip('"') for f in m.group(1).split(",") if f.strip()]
    assert flags, "the override rewrites nothing"
    for flag in flags:
        assert hasattr(args, flag), f"the override reads --{flag}, which the CLI no longer defines"
        assert flag in train_video.HF_MODELS["videomae_base"]


def test_the_matched_family_differs_only_in_the_auxiliary_term():
    """Four passes on every arm; any key outside {negative, objective, what} identical across the
    family; the negative is one the loop actually builds (`h_n = h_r if ... else h_b` is an if/else,
    so `negative: "shuffle"` would silently receive the block shuffle)."""
    arms = train_video.ARMS
    assert set(arms) == set(M_FAMILY) and all(v.get("matched") for v in arms.values())
    assert all(spec["views"] == 4 for spec in arms.values())
    fixed = {k for spec in arms.values() for k in spec} - {"negative", "objective", "what"}
    for key in sorted(fixed):
        assert len({repr(spec.get(key)) for spec in arms.values()}) == 1, key
    assert all(spec["negative"] in {"reverse", "block_shuffle"} for spec in arms.values())
    assert {k for k, v in arms.items() if v.get("objective") == "commitment"} == {"M26"}
    assert {k for k, v in arms.items() if v.get("objective") == "ranking"} == {"M4s", "M25"}


def test_m0_is_the_lambda_zero_point_and_m26s_two_terms_share_their_maximum_authority():
    """One control serves all three arms only if lambda_aux = 0 kills every term. The floor's weight
    is `lambda_aux / kappa^2`: the most it can charge equals the most the commitment can, so the
    guard is silent unless collapse is happening."""
    for arm in ("M4s", "M25", "M26"):
        w = train_video.auxiliary_weights(train_video.ARMS[arm], 0.0, 0.10)
        assert (w["reverse"], w["budget"]) == (0.0, 0.0), arm
    for kappa in (0.05, 0.10, 0.25):
        w = train_video.auxiliary_weights(train_video.ARMS["M26"], 0.1, kappa)
        assert w["reverse"] == pytest.approx(0.1)
        assert w["budget"] * kappa ** 2 == pytest.approx(w["reverse"])
    with pytest.raises(ValueError, match="kappa"):
        train_video.auxiliary_weights(train_video.ARMS["M26"], 0.1, 0.0)


# --------------------------------------------------------------------------------------------
# BatchNorm sees only the labelled view.
# --------------------------------------------------------------------------------------------

def tiny_host(seed: int = 0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Conv3d(3, 4, kernel_size=1), torch.nn.BatchNorm3d(4),
                               torch.nn.ReLU(), torch.nn.Conv3d(4, 2, kernel_size=1),
                               torch.nn.BatchNorm3d(2)).train()


def running_stats(model):
    return [(m.running_mean.clone(), m.running_var.clone(), int(m.num_batches_tracked))
            for m in model.modules() if isinstance(m, torch.nn.BatchNorm3d)]


def same(a, b):
    return all(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]) and x[2] == y[2]
               for x, y in zip(a, b, strict=True))


def clip(seed: int):
    return torch.randn(2, 3, 4, 2, 2, generator=torch.Generator().manual_seed(seed))


def test_the_unlabelled_forwards_leave_no_trace_in_batchnorm():
    """Inside `batchnorm_eval` the running statistics do not move, outside it they DO (so the first
    assertion is not vacuous), gradients still flow, and after one matched step -- `v` in train
    mode, then x, R(v) and block_shuffle(v) under the block -- the statistics equal those of a
    forward of `v` alone."""
    host = tiny_host()
    before = running_stats(host)
    with train_video.batchnorm_eval(host):
        host(clip(1))
    assert same(before, running_stats(host)), "an unlabelled forward updated the running statistics"
    host(clip(1))
    assert not same(before, running_stats(host)), "a plain forward left the statistics untouched"

    x = clip(2).requires_grad_(True)
    with train_video.batchnorm_eval(host):
        host(x).sum().backward()
    assert float(x.grad.abs().sum()) > 0 and host[1].weight.grad is not None
    assert all(m.training for m in host.modules() if isinstance(m, torch.nn.BatchNorm3d))

    host_a = tiny_host(3)
    host_b = copy.deepcopy(host_a)
    v, x = clip(10), clip(11)
    rev_v, _ = train_video.views(v, seed=5, axis=2)
    blk_v = train_video.block_shuffle(v, seed=5, axis=2, block=2)
    host_a(v)
    with train_video.batchnorm_eval(host_a):
        host_a(x), host_a(rev_v), host_a(blk_v)
    host_b(v)
    assert same(running_stats(host_a), running_stats(host_b))
    host_c = copy.deepcopy(host_b)
    host_c(x)
    assert not same(running_stats(host_c), running_stats(host_b)), "the negative control"


def test_the_matched_branch_wraps_exactly_the_three_unlabelled_forwards_and_says_so():
    """Source-level pin: `v` outside the block, x / rev_v / blk_v inside it, and the report records
    how the unlabelled views met BatchNorm, or runs from before and after the fix could be averaged."""
    assert re.search(
        r"logits_v, h_v = model\(v, return_feat=True\)\n(?:[ \t]*#.*\n)*"
        r"[ \t]*with batchnorm_eval\(model\):\n"
        r"[ \t]*_, h_x = model\(x, return_feat=True\)\n"
        r"[ \t]*_, h_r = model\(rev_v, return_feat=True\)\n"
        r"[ \t]*_, h_b = model\(blk_v, return_feat=True\)\n", VIDEO_SOURCE)
    assert '"bn_unlabelled": "eval",' in VIDEO_SOURCE


# --------------------------------------------------------------------------------------------
# One video reader for both corpora: `VideoClips` reads a `ClipSource` through `read_clip`.
# --------------------------------------------------------------------------------------------

def letterbox_like_the_trainer(frames, size, pad):
    import cv2
    h, w = frames.shape[1:3]
    scale = size / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((len(frames), size, size, 3), pad, dtype=np.uint8)
    for t, fr in enumerate(frames):
        out[t, top:top + nh, left:left + nw] = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def test_video_clips_reads_the_span_and_its_picked_frames_mirror(tmp_path):
    """A Charades/EPIC-style span `[0.5, 1.5]` s of a 4 fps clip is frames 2..6; the frames picked
    inside it are the mirror of themselves, so the reversal negative is the same frames in the
    other order and nothing else."""
    pytest.importorskip("cv2")
    pytest.importorskip("decord")
    from playbackward.datasets.video import ClipSource

    path = tmp_path / "shared.mp4"
    synthetic.write_video(path)
    span = ClipSource("c", path, "video", 0.5, 1.5, "", "g", 0)
    ids = synthetic.frame_ids(train_video.VideoClips([span], [0], 4, 32)[0][0])
    assert set(ids) <= set(range(2, 7)) and sorted(ids) == sorted(8 - ids)
    assert synthetic.frame_ids(train_video.VideoClips([span], [0], 3, 32)[0][0]).tolist() == [2, 4, 6]
    whole = ClipSource("w", path, "video", None, None, "", "", 0)
    assert synthetic.frame_ids(train_video.VideoClips([whole], [0], 8, 32)[0][0]).tolist() == list(range(8))


def test_a_span_that_starts_after_the_file_ends_is_refused_by_name(tmp_path):
    """Nine EPIC mirror videos are seconds long where the CSV places actions minutes in. The reader
    used to clamp the end and not the start, so decord was asked for a frame past the file (or,
    clamped, would have returned one repeated frame as the clip). It names the file instead."""
    pytest.importorskip("cv2")
    pytest.importorskip("decord")
    from playbackward.datasets.video import ClipSource, read_clip

    path = tmp_path / "short.mp4"
    synthetic.write_video(path)                       # 8 frames at 4 fps: two seconds of file
    with pytest.raises(ValueError, match="span starts at 5.0 s"):
        read_clip(ClipSource("late", path, "video", 5.0, 6.0, "", "g", 0), 4)
    inside = read_clip(ClipSource("ok", path, "video", 1.0, 1.5, "", "g", 0), 4)
    assert inside.shape[0] == 4


def test_video_clips_on_a_whole_file_equals_the_direct_decode_it_replaced(tmp_path):
    """The ASL-Citizen path is unchanged: the same frames as `decord.VideoReader` +
    `np.rint(np.linspace)` + the letterbox, and that sampler is the package's mirror sampler index
    for index at 16 and 32 frames for every clip length -- so no archived video run moved."""
    pytest.importorskip("cv2")
    decord = pytest.importorskip("decord")
    from playbackward.preprocessing.frames import linspace_indices

    path = tmp_path / "whole.mp4"
    synthetic.write_video(path, frames=8, size=40)   # 32 samples of 8 frames: repeats, mirrored
    vr = decord.VideoReader(str(path), num_threads=1)
    idx = np.rint(np.linspace(0, len(vr) - 1, 32)).astype(np.int64)
    expected = letterbox_like_the_trainer(vr.get_batch(idx).asnumpy(), 24, 7)
    got, label = train_video.VideoClips(train_video.as_sources([str(path)]), [3], 32, 24,
                                        pad_value=(7 / 255, 7 / 255, 7 / 255))[0]
    assert label == 3 and np.array_equal(got, expected)
    for count in (16, 32):
        for T in range(1, 2001):
            assert np.array_equal(np.rint(np.linspace(0, T - 1, count)).astype(np.int64),
                                  linspace_indices(T, count)), (T, count)


# --------------------------------------------------------------------------------------------
# `--manifest`: the CiA corpus is named by its config, never beside the ASL-Citizen hdf5 route.
# --------------------------------------------------------------------------------------------

def test_the_video_cli_takes_a_manifest_and_refuses_it_beside_dataset_or_split_dir():
    """The card's command carries `--manifest ssv2` and no `--dataset`; the stem the board computes
    is `..._cia_ssv2_...`, so the trainer must derive it. Mixing the two routes fails before any
    data, weights or GPU are touched -- `main` is called with a real argv and must exit on its own."""
    parser = video_parser()
    assert parser.parse_args(["--manifest", "ssv2"]).manifest == "ssv2"
    assert parser.parse_args([]).manifest is None
    with pytest.raises(SystemExit):
        parser.parse_args(["--manifest", "kinetics"])
    for extra in (["--dataset", "ASLCitizen2731"], ["--split-dir", "/nowhere"], ["--dataset=x"]):
        with pytest.raises(SystemExit, match="--manifest"):
            train_video.main(["--manifest", "ssv2", *extra])
    assert train_video.MANIFESTS == ("ssv2", "charades", "epic")
    assert train_video.CIA_SPLIT == {"Train": "train", "Val": "validation"}


def test_clips_for_resolves_a_manifest_to_the_cia_classes_and_asl_to_whole_files(tmp_path, monkeypatch):
    """Both routes come back in one shape, and the CiA one is read from `configs/cia/{name}.yaml`."""
    pytest.importorskip("cv2")
    pytest.importorskip("pandas")
    from playbackward.config import VideoDataConfig, load_config

    cfg = synthetic.cia_dataset(tmp_path / "data", "charades")
    configs = tmp_path / "configs" / "cia"
    configs.mkdir(parents=True)
    real = load_config(REPO_ROOT / "configs" / "cia" / "charades.yaml", VideoDataConfig)
    (configs / "charades.yaml").write_text(yaml.safe_dump(
        {k: (str(v) if k.endswith(("_dir", "_path")) else v) for k, v in vars(real).items()}
        | {"clip_dir": str(cfg.clip_dir), "splits_dir": str(cfg.splits_dir)}))
    monkeypatch.setattr(train_video, "REPO_ROOT", tmp_path)
    a = argparse.Namespace(manifest="charades", dataset="unused", split_dir=None)
    sources, labels, classes, dropped = train_video.clips_for(a, "Train")
    assert classes == ["gA:0", "gA:1", "gB:0", "gB:1"] and len(sources) == 8 and dropped == []
    assert sources[0].start == 0.5 and sources[0].stop == 1.5
    v_sources, v_labels, v_classes, _ = train_video.clips_for(a, "Val")
    assert v_classes == classes and len(v_sources) == 4
    assert set(train_video.split_checksums("charades")) == {"train", "validation"}
    with pytest.raises(KeyError):
        train_video.clips_for(a, "Test")
    whole = train_video.as_sources(["/x/y/clip.mp4"])[0]
    assert (whole.clip_id, whole.kind, whole.start, whole.stop) == ("clip", "video", None, None)


# --------------------------------------------------------------------------------------------
# Gradient accumulation: the ViT hosts run micro-batch 8 x 2.
# --------------------------------------------------------------------------------------------

def test_the_optimiser_steps_every_accum_micro_batches_and_always_at_the_end_of_the_epoch():
    assert all(train_video.should_step(i, 10, 1) for i in range(10))
    assert [i for i in range(7) if train_video.should_step(i, 7, 2)] == [1, 3, 5, 6]
    for n in (1, 2, 3, 5, 8, 13):
        for accum in (1, 2, 3, 4):
            assert train_video.should_step(n - 1, n, accum)


def test_the_loop_scales_the_loss_guards_the_step_and_records_the_effective_batch():
    assert "scaler.scale(loss / a.accum_steps).backward()" in VIDEO_SOURCE
    assert re.search(r"if should_step\(step, len\(train_loader\), a\.accum_steps\):\n"
                     r"(?:.*\n){1,8}?\s*scaler\.step\(opt\)\n\s*scaler\.update\(\)\n"
                     r"\s*opt\.zero_grad\(set_to_none=True\)", VIDEO_SOURCE)
    assert VIDEO_SOURCE.count("opt.zero_grad(set_to_none=True)") == 1
    assert '"accum_steps": a.accum_steps, "effective_batch": a.batch * a.accum_steps' in VIDEO_SOURCE
