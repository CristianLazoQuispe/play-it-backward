"""The experiment board: the matrix expands to unique cards, the disk decides the status, and the
queue is seed-major with blocked cards held back."""

from __future__ import annotations

import json
import os
import time

import experiment_board
from conftest import REPO_ROOT

MATRIX = {
    "seeds": [379, 500, 42],
    "gpus": [1, 2],
    "python": "python",
    "families": {
        "pose": {
            "trainer": "scripts/train/train_slr.py", "runs_dir": "runs_slr",
            "stem": "{arm}_{host}_{dataset}_seed{seed}{tag}", "done_file": "{stem}.json",
            "partial_file": "{stem}_best.pth", "log": "logs/pose_{host}_{arm}_s{seed}.log",
            "legacy_log": "logs/rerun_{arm}_s{seed}.log",
            "hosts": ["signert", "spoter"], "arms": ["B2", "M0"],
            "arms_by_host": {"spoter": ["M0"]}, "blocked": {"M0": "matched-family-port"},
            "corpora": {"asl": {"dataset": "ASL", "tag": "_rerun", "priority": 1,
                                "args": "--model {host} --num-classes 2731"}},
        },
        "video": {
            "trainer": "scripts/train/train_video.py", "runs_dir": "runs_video",
            "stem": "{arm}_{host}_{dataset}_seed{seed}{tag}", "done_file": "{stem}_report.json",
            "partial_file": "{stem}_best.pth", "log": "logs/video_{arm}_{short_host}_s{seed}.log",
            "hosts": ["toyhost"], "arms": ["M0", "M4s"],
            "host_args": {"toyhost": "--frames 32 --batch 16"},
            "corpora": {"asl": {"dataset": "ASL", "tag": "_full16", "priority": 2,
                                "args": "--model {host}"},
                        "cia": {"dataset": "cia_ssv2", "tag": "_cia", "priority": 4, "seeds": [379],
                                "blocked": "cia-loader", "args": "--model {host} --manifest ssv2"}},
        },
        "external": {
            "trainer": "scripts/eval/eval_external_checkpoint.py",
            "host_trainer": {"Probe": "scripts/eval_probe.py"},
            "runs_dir": "runs_external", "stem": "{host}_{arm}_{dataset}_seed{seed}_ext",
            "done_file": "{stem}_test_record.json", "partial_file": None,
            "log": "logs/external_{short_host_lower}_test.log",
            "hosts": ["I3D", "Probe"], "arms": ["official"], "arms_by_host": {"Probe": ["probe"]},
            "blocked_hosts": {"Probe": "probe-selected-on-val"}, "seeds": [0],
            "corpora": {"asl": {"dataset": "ASL", "priority": 0,
                                "args": "--host {host_key} --split Test --allow-test"}},
            "host_key": {"I3D": "i3d_asl_citizen", "Probe": "probe_host"},
        },
    },
}


def test_the_matrix_expands_to_unique_cards_with_commands():
    m = experiment_board
    cards = m.cells(MATRIX)
    ids = [c["id"] for c in cards]
    assert len(ids) == len(set(ids))
    # pose: signert x {B2, M0} x 3 seeds + spoter x {M0} x 3 = 9; video: toyhost x 2 arms x (asl x 3 seeds
    # + cia x 1 seed) = 8 -- a corpus may run fewer seeds than its family; external: I3D + Probe = 2
    assert len(cards) == 19
    i3d = next(c for c in cards if c["id"] == "external-I3D-asl-official-s0")
    assert i3d["stem"] == "I3D_official_ASL_seed0_ext" and i3d["blocked_on"] is None
    assert i3d["command"] == ("python scripts/eval/eval_external_checkpoint.py --host i3d_asl_citizen "
                              "--split Test --allow-test --device cuda:{gpu}")
    probe = next(c for c in cards if c["id"] == "external-Probe-asl-probe-s0")
    assert probe["stem"] == "Probe_probe_ASL_seed0_ext"
    assert probe["blocked_on"] == "probe-selected-on-val"
    assert probe["command"].startswith("python scripts/eval_probe.py --host probe_host --split Test "
                                       "--allow-test")
    assert probe["outputs"]["report"] == "runs_external/Probe_probe_ASL_seed0_ext_test_record.json"
    c = next(c for c in cards if c["id"] == "video-toyhost-asl-M4s-s379")
    assert c["stem"] == "M4s_toyhost_ASL_seed379_full16"
    assert c["command"].startswith("python scripts/train/train_video.py --arm M4s --seed 379 --model toyhost")
    assert "--frames 32 --batch 16" in c["command"] and "--tag _full16" in c["command"]
    assert c["command"].endswith("--device cuda:{gpu}")
    assert c["outputs"]["report"] == "runs_video/M4s_toyhost_ASL_seed379_full16_report.json"
    assert c["outputs"]["logs"] == ["logs/video_M4s_toyhost_s379.log"]
    pose = next(c for c in cards if c["id"] == "pose-signert-asl-B2-s500")
    assert pose["outputs"]["logs"] == ["logs/pose_signert_B2_s500.log", "logs/rerun_B2_s500.log"]
    spoter = next(c for c in cards if c["id"] == "pose-spoter-asl-M0-s379")
    assert spoter["blocked_on"] == "matched-family-port"
    assert next(c for c in cards if c["id"] == "video-toyhost-cia-M0-s379")["blocked_on"] == "cia-loader"
    assert not [c for c in cards if c["corpus"] == "cia" and c["seed"] != 379]


def test_the_disk_decides_the_status(tmp_path):
    m = experiment_board
    cards = {c["id"]: c for c in m.cells(MATRIX)}
    root = tmp_path
    (root / "runs_video").mkdir()
    (root / "runs_slr").mkdir()
    (root / "logs").mkdir()
    # done: a report with `best`
    done = root / "runs_video/M0_toyhost_ASL_seed379_full16_report.json"
    done.write_text(json.dumps({"best": {"top1": 0.6}}))
    # inprogress: a partial checkpoint
    (root / "runs_video/M4s_toyhost_ASL_seed379_full16_best.pth").write_bytes(b"x")
    # inprogress: a fresh log
    (root / "logs/rerun_B2_s500.log").write_text("epoch 1")
    # crashed: a stale log only
    stale = root / "logs/pose_signert_B2_s42.log"
    stale.write_text("Traceback")
    old = time.time() - 5 * 3600
    os.utime(stale, (old, old))
    # a report without `best` is not done
    (root / "runs_slr/B2_signert_ASL_seed379_rerun.json").write_text(json.dumps({"epochs": 200}))

    assert m.status_of(cards["video-toyhost-asl-M0-s379"], root) == ("done", None)
    assert m.status_of(cards["video-toyhost-asl-M4s-s379"], root) == ("inprogress", None)
    assert m.status_of(cards["pose-signert-asl-B2-s500"], root) == ("inprogress", None)
    st, note = m.status_of(cards["pose-signert-asl-B2-s42"], root)
    assert st == "todo" and note.startswith("crashed")
    assert m.status_of(cards["pose-signert-asl-B2-s379"], root)[0] == "inprogress"
    assert m.status_of(cards["video-toyhost-asl-M0-s500"], root) == ("todo", None)


def test_the_real_matrix_names_the_dataset_on_every_asl_command():
    """A card that omits `--dataset` launches whatever the trainer defaults to (a VideoMAE M0 cell once
    crashed on a 100-gloss default)."""
    m = experiment_board
    cards = m.cells(m.load_matrix(REPO_ROOT / "configs" / "matrix.yaml"))
    asl = [c for c in cards if c["family"] in ("pose", "video") and c["corpus"] == "asl2731"]
    assert asl
    for c in asl:
        assert f"--dataset {c['dataset']}" in c["command"], c["id"]


def test_the_real_matrix_runs_every_cia_cell_through_manifest_at_seed_379():
    """The CiA cards are launchable as written: `--manifest {name}` and `--tag _cia`, no --dataset
    (the trainer derives `cia_{name}`), the stem the trainer will write, seed 379 only, and blocked
    on nothing."""
    m = experiment_board
    cards = [c for c in m.cells(m.load_matrix(REPO_ROOT / "configs" / "matrix.yaml"))
             if c["family"] == "video" and c["corpus"].startswith("cia_")]
    assert len(cards) == 12 and {c["seed"] for c in cards} == {379}
    for c in cards:
        name = c["corpus"].removeprefix("cia_")
        assert f" --manifest {name} " in c["command"] and " --tag _cia " in c["command"]
        assert "--dataset" not in c["command"]
        assert c["stem"] == f"{c['arm']}_{c['host']}_cia_{name}_seed379_cia"
        assert c["blocked_on"] is None, c["id"]




def test_the_real_matrix_runs_spoter_ce_at_every_seed_and_its_auxiliary_arms_at_379():
    """SPOTER is blind by construction: CE is its control at every seed, and the three auxiliary arms
    exist at the body seed only. A board that expanded them at 500 and 42 would list six
    cells nobody will launch as todo forever."""
    m = experiment_board
    cards = [c for c in m.cells(m.load_matrix(REPO_ROOT / "configs" / "matrix.yaml"))
             if c["family"] == "pose" and c["host"] == "spoter"]
    got = sorted((c["arm"], c["seed"]) for c in cards)
    assert got == sorted([("M0", 379), ("M0", 500), ("M0", 42),
                          ("M4s", 379), ("M25", 379), ("M26", 379)])
    for c in cards:
        assert c["stem"] == f"{c['arm']}_spoter_ASLCitizen2731_seed{c['seed']}_rerun"
