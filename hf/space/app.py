"""Play It Backward -- the reversal test, live.

Pick an example or upload (or record) one isolated ASL sign. The demo extracts 96 body/hand/face
keypoints per frame and feeds the clip to the paper's pose recognizers trained on ASL-Citizen
(2,731 glosses) -- PocketSign, TGCN and GCN-BERT, each as "CE (reference)" and "+ reverse negative"
(seed 379) -- once forward and once played backward. When the predicted sign belongs to an
ASL-Citizen-Rev38 reversal pair, the expected answer for the reversed clip is its mate.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import logging
import os
import time
from functools import cache
from pathlib import Path

import numpy as np
import pose96
import recognizers as R
import torch

# No usage analytics; this also skips Gradio's theme-comparison path in launch(), which raises on a
# custom theme whose font list mixes GoogleFont objects and plain names.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

log = logging.getLogger("play-it-backward")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

HERE = Path(__file__).resolve().parent
MODELS_REPO = os.environ.get("MODELS_REPO", "CristianLazoQuispe/play-it-backward-models")
LOCAL_CKPT_DIR = os.environ.get("PIB_CKPT_DIR")  # local testing: a local copy of the models repo
MAX_VIDEO_FRAMES = int(os.environ.get("MAX_VIDEO_FRAMES", "240"))
# 'performance' (the paper's extractor) runs a 384x288 RTMW-x per frame: minutes on a free CPU.
MAX_FRAMES_BY_MODE = {"performance": min(120, MAX_VIDEO_FRAMES)}
DEFAULT_MODE = os.environ.get("POSE_MODE", "lightweight")
POSE_MODES = ["lightweight", "balanced", "performance"]

# Which models a run uses. Each recognizer comes in two arms, CE (reference) and + reverse negative.
COMPARE = "Compare all three"
RECOGNIZERS = {
    "PocketSign": ["pocketsign/ce", "pocketsign/revneg"],
    "TGCN": ["tgcn/ce", "tgcn/revneg"],
    "GCN-BERT": ["gcn_bert/ce", "gcn_bert/revneg"],
    COMPARE: list(R.MODEL_KEYS),
}
DEFAULT_RECOGNIZER = "PocketSign"

LINKS = [  # (label, url or None, icon)
    ("Paper", None, "paper"),  # VISAPP 2027; no public PDF yet, so the button reads "soon"
    ("Code", "https://github.com/CristianLazoQuispe/play-it-backward", "code"),
    ("Project page", "https://cristianlazoquispe.github.io/play-it-backward/", "page"),
    ("Dataset", "https://huggingface.co/datasets/CristianLazoQuispe/ASL-Citizen-Rev38", "data"),
    ("Models", "https://huggingface.co/CristianLazoQuispe/play-it-backward-models", "model"),
]

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# ------------------------------------------------------------------ assets

VOCAB: list[str] = json.loads((HERE / "vocab_aslcitizen2731.json").read_text())
VOCAB_INDEX = {g: i for i, g in enumerate(VOCAB)}


def _load_pairs():
    mate, info, rows = {}, {}, []
    with (HERE / "pairs.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            a, b = r["gloss_a"], r["gloss_b"]
            mate[a], mate[b] = b, a
            info[a] = info[b] = r
            rows.append(r)
    return mate, info, rows


MATE, PAIR_INFO, PAIR_ROWS = _load_pairs()
# The two temporally symmetric glosses (sym_a / sym_b = Simetrico in configs/asl/pairs_certified.csv of the
# code repository): played backward they read as themselves, so under the paper's rule A their reversed
# clips have no mate to name; only CANNOT->KICK1 and MISSING->ERUPT1 are scored.
SYMMETRIC = frozenset({"KICK1", "ERUPT1"})


def expected_mate(gloss: str | None) -> str | None:
    """The mate a reversed clip of `gloss` should be read as, or None (no pair, or a symmetric gloss)."""
    if not gloss or gloss in SYMMETRIC:
        return None
    return MATE.get(gloss)


def stratum_name(r: dict) -> str:
    return "Exact" if r["stratum"] == "exact" else "Almost Exact"


def _load_connections():
    conns = []
    with (HERE / "connections_96.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if not r["origin"] or not r["target"]:
                continue
            col = tuple(int(v) for v in r["color"].strip("()").split(","))
            conns.append((int(float(r["origin"])) - 1, int(float(r["target"])) - 1, col))
    return conns


CONNECTIONS = _load_connections()


def get_model(key: str):
    return R.get_model(key, MODELS_REPO, LOCAL_CKPT_DIR, len(VOCAB))


@cache
def get_pose_model(mode: str):
    from rtmlib import Wholebody

    return Wholebody(mode=mode, backend="onnxruntime", device="cpu", to_openpose=False)


MODEL_ERROR: str | None = None


def preload() -> None:
    """Load the six recognizers and the default pose model before the UI starts.

    A failure is kept in MODEL_ERROR and shown in the UI (the Space still starts), so a missing
    checkpoint is reported at once instead of after the pose step.
    """
    global MODEL_ERROR
    t0 = time.time()
    try:
        for key in R.MODEL_KEYS:
            get_model(key)
    except Exception as exc:  # noqa: BLE001
        MODEL_ERROR = str(exc)
        log.error("model preload failed: %s", exc)
    try:
        get_pose_model(DEFAULT_MODE)
    except Exception as exc:  # noqa: BLE001
        log.error("pose model preload failed: %s", exc)
    log.info("preload done in %.1fs (models %s)", time.time() - t0, "FAILED" if MODEL_ERROR else "ok")


# ------------------------------------------------------------------ examples

EXAMPLES_DIR = HERE / "examples"


def _load_examples() -> list[dict]:
    path = EXAMPLES_DIR / "examples.csv"
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


EXAMPLES = _load_examples()
EXAMPLE_BY_SHA1 = {e["sha1"]: e for e in EXAMPLES}


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def precomputed_pose(video_path: str):
    """`(points96, meta, example row)` when the video is one of the bundled examples, else None."""
    try:
        ex = EXAMPLE_BY_SHA1.get(_sha1(video_path))
    except OSError:
        return None
    if not ex:
        return None
    z = np.load(EXAMPLES_DIR / ex["file"].replace(".mp4", ".npz"))
    meta = {k: (float(z[k]) if k == "fps" else int(z[k])) for k in ("n_frames", "width", "height", "fps")}
    return z["points"], meta, ex


# ------------------------------------------------------------------ inference


def frame_cap(mode: str) -> int:
    return MAX_FRAMES_BY_MODE.get(mode, MAX_VIDEO_FRAMES)


def run_pipeline(video_path: str, mode: str = DEFAULT_MODE, keys=None) -> dict:
    """Video -> 96-pt pose -> the chosen models, forward and reversed. Returns plain data.

    A bundled example skips pose estimation: its keypoints were extracted beforehand with the
    paper's extractor (`performance` mode).
    """
    keys = list(keys or RECOGNIZERS[DEFAULT_RECOGNIZER])
    for key in keys:  # fail fast, before the slow pose step
        get_model(key)
    timings = {}
    t0 = time.time()
    pre = precomputed_pose(video_path)
    example = None
    if pre is not None:
        pts, meta, example = pre
        mode = "performance, precomputed"
    else:
        pts, meta = pose96.estimate_video(video_path, mode=mode, model=get_pose_model(mode),
                                          max_frames=frame_cap(mode))
    timings["pose"] = time.time() - t0
    x, kept = pose96.preprocess(pts)
    if len(x) == 0:
        raise ValueError("no frame kept: no hand was detected. Film the upper body with both hands "
                         "in view.")
    t1 = time.time()
    out = R.run_all(x, keys, MODELS_REPO, LOCAL_CKPT_DIR, len(VOCAB))
    timings["models"] = time.time() - t1
    timings["total"] = time.time() - t0
    return {"x": x, "kept": kept, "meta": meta, "probs": out, "timings": timings, "keys": keys,
            "mode": mode, "example": example}


def topk(p: np.ndarray, k: int = 5):
    idx = np.argsort(-p)[:k]
    return [(VOCAB[i], float(p[i])) for i in idx]


def rank_of(p: np.ndarray, gloss: str) -> int:
    return int(1 + np.sum(p > p[VOCAB_INDEX[gloss]]))


# ------------------------------------------------------------------ rendering

GIF_BG = (31, 35, 40)


def render_gif(x: np.ndarray, width: int, height: int, fps: float, reverse: bool = False,
               size: int = 300) -> str:
    """Animated skeleton of the model input, as a base64 GIF data URI."""
    from PIL import Image, ImageDraw

    joints = pose96.as_joints(x) + 0.5  # back to frame units; missing points sit at (0, 0)
    if reverse:
        joints = joints[::-1]
    # Pixel space, then crop to the box every detected point of the clip falls in (+ margin).
    pix = joints * np.array([width, height], dtype=np.float64)
    valid_all = ~((np.abs(joints[..., 0]) < 1e-6) & (np.abs(joints[..., 1]) < 1e-6))
    pts = pix[valid_all] if valid_all.any() else np.array([[0, 0], [width, height]], float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    margin = 0.1 * (hi - lo).max()
    lo, hi = lo - margin, hi + margin
    scale = size / max((hi - lo).max(), 1e-6)
    w, h = max(1, int((hi[0] - lo[0]) * scale)), max(1, int((hi[1] - lo[1]) * scale))
    frames = []
    for px, valid in zip((pix - lo) * scale, valid_all, strict=True):
        img = Image.new("RGB", (w, h), GIF_BG)
        draw = ImageDraw.Draw(img)
        for a, b, col in CONNECTIONS:
            if valid[a] and valid[b]:
                draw.line([tuple(px[a]), tuple(px[b])], fill=col, width=2)
        for i in np.flatnonzero(valid):
            r = 1.2
            draw.ellipse([px[i, 0] - r, px[i, 1] - r, px[i, 0] + r, px[i, 1] + r], fill=(232, 234, 237))
        frames.append(img)
    buf = io.BytesIO()
    duration = int(1000 / fps) if fps and fps > 1 else 33
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=duration,
                   loop=0, optimize=False)
    return "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()


def _e(s) -> str:
    return html.escape(str(s))


def _topk_table(rows, caption: str, side: str, mate: str | None = None, same_as: str | None = None) -> str:
    out = [f'<table class="pib-top"><caption class="{side}">{_e(caption)}</caption>'
           '<thead><tr><th class="n">#</th><th>Gloss</th><th class="p">Prob.</th></tr></thead><tbody>']
    for i, (g, p) in enumerate(rows, 1):
        cls, tag = "", ""
        if mate and g == mate:
            cls, tag = "is-mate", '<span class="pib-tag mate">mate</span>'
        elif same_as and g == same_as:
            cls, tag = "is-same", '<span class="pib-tag same">= forward</span>'
        bar = (f'<span class="pib-track"><span class="pib-fill {side}" '
               f'style="width:{max(1.5, 100 * p):.1f}%"></span></span>')
        out.append(f'<tr class="{cls}"><td class="n">{i}</td><td class="g">{_e(g)}{tag}</td>'
                   f'<td class="p"><span class="pib-pv">{p:.3f}</span>{bar}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)


def _verdict(rev: np.ndarray, fwd_top: str, mate: str | None) -> tuple[str, str]:
    """(css class, html) for the reversed clip of one model."""
    rev_top = VOCAB[int(np.argmax(rev))]
    if mate:
        r = rank_of(rev, mate)
        if r == 1:
            return "ok", f"names the mate <b>{_e(mate)}</b>"
        return "no", f"answers <b>{_e(rev_top)}</b>; mate {_e(mate)} at rank {r:,}"
    same = rev_top == fwd_top
    return "neutral", f"answers <b>{_e(rev_top)}</b> ({'same as' if same else 'differs from'} forward)"


def render_results(res: dict, declared: str | None) -> str:
    probs, keys = res["probs"], res["keys"]
    tops = {k: topk(probs[k]["forward"])[0][0] for k in keys}
    parts = []
    ex = res.get("example")

    # 1. summary: which pair the reversed clip is scored against
    if not declared and ex:
        declared = ex["gloss"]
    anchors = {k: declared or tops[k] for k in keys}
    agreed = len(set(anchors.values())) == 1
    anchor = anchors[keys[0]] if agreed else None
    n = len(keys)
    if ex:
        lead = (f"WLASL example: a clip of <b>{_e(ex['gloss'])}</b> "
                f"({_e(ex['source'])}, WLASL video {_e(ex['wlasl_video_id'])}).")
    elif declared:
        lead = f"You declared <b>{_e(declared)}</b>."
    elif anchor:
        lead = ("Both models read" if n == 2 else f"All {n} models read") + \
            f" the forward clip as <b>{_e(anchor)}</b>."
    else:
        lead = ("The models disagree on the forward clip ("
                + ", ".join(f"{_e(R.label(k))}: <b>{_e(tops[k])}</b>" for k in keys) + ").")
    if anchor and anchor in SYMMETRIC:
        pair = ""
        expect = (f"{lead} {_e(anchor)} belongs to the ASL-Citizen-Rev38 pair {_e(MATE[anchor])} &#8644; "
                  f"{_e(anchor)}, but it is temporally symmetric: played backward it still reads as "
                  f"{_e(anchor)}, so its reversed clip has no mate to name (the paper scores this pair one "
                  f"way only, {_e(MATE[anchor])} &rarr; {_e(anchor)}).")
    elif anchor and anchor in MATE:
        r = PAIR_INFO[anchor]
        pair = (f'<span class="pib-pair"><b>{_e(anchor)}</b><span class="arr">&#8644;</span>'
                f'<b>{_e(MATE[anchor])}</b><span class="pib-strat">{stratum_name(r)} pair</span></span>')
        expect = (f"{lead} It belongs to an ASL-Citizen-Rev38 reversal pair, so the expected answer "
                  f"for the reversed clip is <b>{_e(MATE[anchor])}</b>.")
    elif anchor:
        pair = ""
        expect = (f"{lead} {_e(anchor)} is not in ASL-Citizen-Rev38, so the reversed clip has no "
                  "verified expected answer; the table only shows whether the answer changes.")
    else:
        pair = ""
        expect = f"{lead} Each model's reversed clip is scored against the mate of its own answer."
    parts.append(f'<div class="pib-summary">{pair}<p>{expect}</p></div>')

    # 2. comparison table (one row per model; hosts separated when several are compared)
    rows, prev_host = [], None
    for k in keys:
        host = k.split("/")[0]
        fwd, rev = probs[k]["forward"], probs[k]["reversed"]
        f1 = topk(fwd, 1)[0]
        r1 = topk(rev, 1)[0]
        mate = expected_mate(anchors[k])
        cls, text = _verdict(rev, f1[0], mate)
        mark = {"ok": "&#10003;", "no": "&#10007;", "neutral": "&#8211;"}[cls]
        sep = ' class="pib-host"' if prev_host is not None and host != prev_host else ""
        prev_host = host
        rows.append(
            f'<tr{sep}><th scope="row">{_e(R.label(k))}</th>'
            f'<td data-l="Forward clip"><span><b>{_e(f1[0])}</b> <span class="pib-dim">{f1[1]:.2f}</span>'
            "</span></td>"
            f'<td data-l="Reversed clip"><span><b>{_e(r1[0])}</b> '
            f'<span class="pib-dim">{r1[1]:.2f}</span></span></td>'
            f'<td data-l="Expected answer" class="pib-v {cls}"><span><span class="mk">{mark}</span>'
            f"{text}</span></td></tr>")
    parts.append('<div class="pib-scroll"><table class="pib-cmp"><colgroup><col class="m"><col class="f">'
                 '<col class="r"><col class="v"></colgroup><thead><tr><th>Model</th>'
                 '<th>Forward clip</th><th>Reversed clip</th><th>Reversed clip vs. expected answer</th>'
                 f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')

    # 3. top-5 per model (folded away when several recognizers are compared)
    cards = []
    for k in keys:
        f5, r5 = topk(probs[k]["forward"]), topk(probs[k]["reversed"])
        mate = expected_mate(anchors[k])
        cards.append(
            f'<section class="pib-card"><h4>{_e(R.label(k))}</h4><div class="pib-cols">'
            + _topk_table(f5, "Forward clip, top 5", "fwd")
            + _topk_table(r5, "Reversed clip, top 5", "rev", mate=mate, same_as=f5[0][0])
            + "</div></section>")
    block = f'<div class="pib-cards">{"".join(cards)}</div>'
    if n > 2:
        block = f'<details class="pib-more"><summary>Top 5 of each model</summary>{block}</details>'
    parts.append(block)

    m, t = res["meta"], res["timings"]
    pose_t = ("precomputed with the paper's extractor (performance mode)" if ex
              else f"{_e(res['mode'])} mode, {t['pose']:.1f}&nbsp;s")
    parts.append(f'<p class="pib-meta">{m["n_frames"]} video frames ({m["width"]}&times;{m["height"]}, '
                 f'{m["fps"]:.0f} fps) &rarr; {len(res["x"])} frames after the training filters. '
                 f'Pose: {pose_t}; '
                 f'{n} models: {t["models"]:.2f}&nbsp;s.'
                 + (" TGCN and GCN-BERT read the centred 50-frame window of the clip, as in the paper."
                    if any(not k.startswith("pocketsign") for k in keys) else "")
                 + (" GCN-BERT's trained answers do not change with frame order, so its forward and "
                    "reversed answers are the same." if any(k.startswith("gcn_bert") for k in keys)
                    else "")
                 + "</p>")
    return '<div class="pib-out">' + "".join(parts) + "</div>"


def render_gifs(res: dict) -> str:
    m = res["meta"]
    fwd = render_gif(res["x"], m["width"], m["height"], m["fps"], reverse=False)
    rev = render_gif(res["x"], m["width"], m["height"], m["fps"], reverse=True)
    return ('<div class="pib-gifs">'
            f'<figure><img src="{fwd}" alt="Skeleton of the clip, forward"><figcaption>'
            '<span class="dot fwd"></span>Forward</figcaption></figure>'
            f'<figure><img src="{rev}" alt="Skeleton of the clip, played backward"><figcaption>'
            '<span class="dot rev"></span>Reversed</figcaption></figure></div>'
            '<p class="pib-note">The 96 keypoints after the training filters, played forward and '
            "backward. These keypoints are the only input the models see.</p>")


EMPTY = ('<div class="pib-empty"><p class="t">Results appear here.</p>'
         "<p>Click one of the <b>examples</b> for an instant answer, or upload or record one isolated "
         "sign and press <b>Play it forward and backward</b>. Each model reads the clip twice, as "
         "recorded and played backward.</p></div>")


def predict(video, mode, declared, recognizer=DEFAULT_RECOGNIZER):
    if not video:
        return '<div class="pib-alert">Pick an example, or upload or record a video of one isolated sign '\
               "first.</div>", ""
    if MODEL_ERROR:
        return f'<div class="pib-alert"><b>Models unavailable.</b> {_e(MODEL_ERROR)}</div>', ""
    try:
        res = run_pipeline(video, mode, RECOGNIZERS.get(recognizer, RECOGNIZERS[DEFAULT_RECOGNIZER]))
    except Exception as exc:  # noqa: BLE001 -- show the error in the UI rather than a stack trace
        log.exception("prediction failed")
        return f'<div class="pib-alert"><b>Error.</b> {_e(exc)}</div>', ""
    declared = None if declared in (None, "", AUTO) else declared
    return render_results(res, declared), render_gifs(res)


# ------------------------------------------------------------------ UI

ICONS = {
    "paper": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>',
    "code": '<path d="m9 8-4 4 4 4M15 8l4 4-4 4"/>',
    "page": ('<circle cx="12" cy="12" r="9"/>'
             '<path d="M3 12h18M12 3c3 3.5 3 14.5 0 18M12 3c-3 3.5-3 14.5 0 18"/>'),
    "data": ('<ellipse cx="12" cy="6" rx="7" ry="3"/>'
             '<path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/>'),
    "model": '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9z"/><path d="m4 7.5 8 4.5 8-4.5M12 12v9"/>',
}


def _icon(name: str) -> str:
    return (f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>')


def _links_html() -> str:
    out = []
    for label, url, icon in LINKS:
        if url:
            out.append(f'<a class="pib-btn" href="{url}" target="_blank" rel="noopener">{_icon(icon)}'
                       f"<span>{label}</span></a>")
        else:
            out.append(f'<span class="pib-btn is-off" aria-disabled="true">{_icon(icon)}<span>{label}</span>'
                       "<small>soon</small></span>")
    return "".join(out)


AUTHORS = [
    ("Cristian Lazo Quispe", "1"),
    ("Marieth Franciss Perez Zevallos", "2"),
    ("Alytza Thalía Cano Rodríguez", "1"),
    ("Larry Umberger", "3"),
    ("Gissella Bejarano", "4"),
]
AFFILS = [
    ("1", "Universidad Nacional de Ingeniería, Peru"),
    ("2", "Universidad Nacional del Centro del Perú, Peru"),
    ("3", "Baylor University, USA"),
    ("4", "Marist University, USA"),
]

HEADER = f"""
<header class="pib-hero">
  <h1 class="pib-title">Play It Backward: Do Sign Language Recognizers Read the Direction of Time?</h1>
  <p class="pib-authors">{", ".join(f'<span>{_e(n)}<sup>{s}</sup></span>' for n, s in AUTHORS)}</p>
  <p class="pib-affils">{"".join(f'<span><sup>{s}</sup>{_e(a)}</span>' for s, a in AFFILS)}</p>
  <p class="pib-venue"><span class="pib-pill">VISAPP 2027 &middot; accepted</span></p>
  <nav class="pib-links" aria-label="Project links">{_links_html()}</nav>
</header>
<p class="pib-lead">Played backward, <b>PROMOTE</b> looks like <b>DEMOTE</b>. Pick an example or sign
one word: the paper's recognizers read the clip as recorded and played backward, and the demo checks
whether the reversed clip is read as the mate sign.</p>
"""

EXPLAIN = """
Many signs are the time reversal of another sign: **PROMOTE** played backward looks like **DEMOTE**,
**SUNRISE** like **SUNSET**, **BORROW** like **LEND**. For such a pair the reversed clip has an expected
answer, the *mate*. Playing a clip backward therefore separates a recognizer that only *uses frame
order* from one that *reads the direction of time*.

**ASL-Citizen-Rev38** has 38 reversal pairs on the official ASL-Citizen test split (19 Exact,
19 Almost Exact). The pairs were graded by two annotators and verified pair by pair by a Deaf native
ASL signer, one of the authors (L.U.), who took no part in developing the models. Two glosses, KICK1
and ERUPT1 (†), are temporally symmetric: played backward they read as themselves, so their pairs are
scored one way only, which leaves 442 scored clips in the 19 Exact pairs. On them, training
PocketSign against each clip's own reversed copy (the reverse negative, a positive control for the
test) makes it name the mate on **52.0%** of the reversed clips instead of **43.2%** (51.4% against
44.3% over three seeds; in-sample, since this model proposed the candidate pairs). Global top-1
barely moves (0.719 → 0.730): reading direction on these pairs could raise top-1 by at most 0.27
points. A high top-1 is like a perfect score on an exam that never asks the question; the reversal
test asks it.

**The recognizers.** PocketSign, TGCN and GCN-BERT, the three pose recognizers of the paper's
reversal test, each trained twice on ASL-Citizen (seed 379): with cross-entropy alone, *CE
(reference)*, and with the reverse negative added. *Compare all three* runs the six models on the
same clip. GCN-BERT gives the same answer forward and backward: it has a trainable positional scalar
per frame, so this invariance is learned, and it is what the reversal test reports for a model that
reads no direction.

**Try it.** Click an example, or sign one of the glosses listed under *The 38 verified reversal
pairs* (for example PROMOTE, SUNRISE or BORROW). Face the camera, with the upper body and both hands
visible.
"""

DISCLAIMER = """
**Disclaimer.** This is a research demo, not an interpreter. The models know 2,731 isolated
ASL-Citizen glosses and were trained on webcam recordings of a limited group of signers. Expect
errors on other signers, framings, lighting or regional variants.

**Pose.** The paper's models read the 96-point pose of ASL-Citizen released with the authors'
WholeBodyPose framework: RTMPose / RTMW whole-body keypoints from rtmlib in `performance` mode,
keypoint threshold 2.5. This demo runs the same extractor, but defaults to the lighter `lightweight`
mode for speed. The lighter modes score keypoints on a different scale, so their thresholds were
recalibrated (0.4 lightweight, 0.5 balanced). Keypoints, and therefore predictions, can differ from
the paper's. `performance` mode matches the paper but can take minutes on this CPU, so it reads only
the first 120 frames; the other modes read up to 240.

**Examples.** The six example clips come from WLASL (Li et al., WACV 2020), redistributed under
its Computational Use of Data Agreement for academic, non-commercial use; the videos remain the
property of the ASL dictionaries they were collected from. Their keypoints were extracted beforehand
with the paper's extractor (`performance` mode), so an example answers at once. None of them belongs
to ASL-Citizen or was used for training. Sources and licence: `examples/README.md` in this Space.

**Privacy.** An uploaded video is processed in memory and not stored.
"""


def pairs_md() -> str:
    rows = ["| # | Gloss A | Gloss B | Stratum |", "|---:|---|---|---|"]
    for r in PAIR_ROWS:
        a, b = (g + (" †" if g in SYMMETRIC else "") for g in (r["gloss_a"], r["gloss_b"]))
        rows.append(f'| {r["pair_id"]} | {a} | {b} | {stratum_name(r)} |')
    rows.append("\n† temporally symmetric: played backward it reads as itself; its pair is scored "
                "one way only.")
    return "\n".join(rows)


AUTO = "Auto: each model's forward answer"

FONTS_HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@'
    '8..60,500;8..60,600&display=swap">'
)


def make_theme():
    import gradio as gr

    teal = gr.themes.Color(
        name="pib_teal", c50="#eef8f5", c100="#d3eee6", c200="#a8dccd", c300="#72c3ad",
        c400="#3fae9d", c500="#0f7f6a", c600="#0c6d5b", c700="#0a5a4b", c800="#08483c",
        c900="#063a31", c950="#042822",
    )
    return gr.themes.Base(
        primary_hue=teal,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.gray,
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_md,
        text_size=gr.themes.sizes.text_md,
        font=[gr.themes.GoogleFont("Noto Sans"), "-apple-system", "BlinkMacSystemFont", "Segoe UI", "Roboto",
              "Helvetica Neue", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "SFMono-Regular", "Menlo",
                   "Consolas", "monospace"],
    ).set(
        body_background_fill="#ffffff",
        body_background_fill_dark="#121417",
        body_text_color="#1f2328",
        body_text_color_dark="#e6e8eb",
        body_text_color_subdued="#5c636b",
        body_text_color_subdued_dark="#a2a8b0",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#181b1f",
        background_fill_secondary="#f6f7f8",
        background_fill_secondary_dark="#1e2227",
        border_color_primary="#e3e5e8",
        border_color_primary_dark="#2e333a",
        block_background_fill="#ffffff",
        block_background_fill_dark="#181b1f",
        block_border_color="#e3e5e8",
        block_border_color_dark="#2e333a",
        block_border_width="1px",
        block_shadow="none",
        block_shadow_dark="none",
        block_label_background_fill="#ffffff",
        block_label_background_fill_dark="#181b1f",
        block_label_text_color="#3b4148",
        block_label_text_color_dark="#c3c8ce",
        block_title_text_color="#1f2328",
        block_title_text_color_dark="#e6e8eb",
        block_title_text_weight="600",
        block_label_text_weight="500",
        input_background_fill="#ffffff",
        input_background_fill_dark="#121417",
        input_border_color="#cfd3d8",
        input_border_color_dark="#3a4048",
        input_shadow="none",
        input_shadow_focus="0 0 0 3px rgba(15,127,106,.18)",
        button_primary_background_fill="#0f7f6a",
        button_primary_background_fill_hover="#0c6d5b",
        button_primary_background_fill_dark="#169c83",
        button_primary_background_fill_hover_dark="#12846f",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_border_color="#0f7f6a",
        button_primary_border_color_dark="#169c83",
        button_large_text_weight="600",
        button_large_radius="999px",
        checkbox_label_background_fill_selected="#eef8f5",
        checkbox_label_background_fill_selected_dark="#0f2e28",
        checkbox_label_border_color_selected="#0f7f6a",
        checkbox_label_border_color_selected_dark="#3fae9d",
        checkbox_background_color_selected="#0f7f6a",
        checkbox_border_color_selected="#0f7f6a",
        link_text_color="#1d5fb4",
        link_text_color_dark="#7fb0ec",
        link_text_color_visited="#1d5fb4",
        link_text_color_visited_dark="#7fb0ec",
        accordion_text_color="#1f2328",
        accordion_text_color_dark="#e6e8eb",
        table_border_color="#e3e5e8",
        table_border_color_dark="#2e333a",
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#181b1f",
        table_odd_background_fill="#f9fafb",
        table_odd_background_fill_dark="#1c2025",
    )


CSS = """
:root, .light {
  --pib-ink: #1f2328; --pib-ink2: #3b4148; --pib-muted: #5c636b; --pib-line: #e3e5e8;
  --pib-soft: #f6f7f8; --pib-btn: #363636; --pib-btn-h: #1f1f1f; --pib-btn-off: #6b7076;
  --pib-fwd: #3b6fa3; --pib-rev: #0f7f6a; --pib-ok-bg: #e8f5f1; --pib-ok: #0b5a4b;
  --pib-no-bg: #fbeeed; --pib-no: #9a2d22; --pib-mate-bg: #e3f3ee; --pib-pill-bg: #f6f7f8;
  --pib-serif: "Source Serif 4", Georgia, "Times New Roman", serif;
}
.dark {
  --pib-ink: #e6e8eb; --pib-ink2: #c3c8ce; --pib-muted: #a2a8b0; --pib-line: #2e333a;
  --pib-soft: #1e2227; --pib-btn: #2a2f35; --pib-btn-h: #353b42; --pib-btn-off: #23272c;
  --pib-fwd: #7fa8d6; --pib-rev: #3fae9d; --pib-ok-bg: #12302a; --pib-ok: #7fd3bf;
  --pib-no-bg: #3a1d1a; --pib-no: #f0a49b; --pib-mate-bg: #143a32; --pib-pill-bg: #1e2227;
}
.gradio-container { max-width: 1120px !important; margin: 0 auto !important; }
footer { opacity: .7; }

/* header */
.pib-hero { text-align: center; padding: 44px 8px 6px; }
.pib-title { font-family: var(--pib-serif); font-weight: 600; font-size: 40px; line-height: 1.18;
  letter-spacing: -.012em; margin: 0 auto 18px; max-width: 880px; color: var(--pib-ink); }
.pib-authors { font-size: 18px; line-height: 1.6; margin: 0 auto 4px; max-width: 860px;
  color: var(--pib-ink); text-wrap: balance; }
.pib-authors span { white-space: nowrap; }
.pib-affils { font-size: 15px; line-height: 1.6; margin: 0 auto; max-width: 860px;
  color: var(--pib-ink2); text-wrap: balance; }
.pib-affils span { display: inline-block; margin: 0 .55em; }
.pib-hero sup { font-size: .68em; line-height: 0; margin-left: 1px; }
.pib-venue { margin: 14px 0 0; }
.pib-pill { display: inline-block; font-size: 13.5px; font-weight: 600; color: var(--pib-ink2);
  background: var(--pib-pill-bg); border: 1px solid var(--pib-line); border-radius: 999px;
  padding: 3px 12px; letter-spacing: .01em; }
.pib-links { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin: 20px 0 0; }
.pib-btn { display: inline-flex; align-items: center; gap: 7px; height: 38px; padding: 0 17px;
  border-radius: 999px; background: var(--pib-btn); color: #fff !important; font-size: 15px;
  font-weight: 500; text-decoration: none !important; transition: background-color .15s ease; }
.pib-btn *, .pib-btn:visited { color: inherit !important; }
.prose a.pib-btn, a.pib-btn:visited { color: #fff !important; }
.dark .pib-btn { box-shadow: inset 0 0 0 1px #3a4048; }
.pib-btn:hover { background: var(--pib-btn-h); }
.pib-btn svg { width: 16px; height: 16px; flex: none; }
.pib-btn small { font-size: 11.5px; opacity: .85; margin-left: 1px; }
.pib-btn.is-off, .pib-btn.is-off:hover { background: var(--pib-btn-off); cursor: default; }
.dark .pib-btn.is-off { color: #9aa1a9 !important; }
.pib-lead { max-width: 720px; margin: 22px auto 8px; text-align: center; font-size: 16.5px;
  line-height: 1.6; color: var(--pib-ink2); text-wrap: balance; }

/* section titles */
.pib-h { font-family: var(--pib-serif); font-weight: 600; font-size: 21px; margin: 4px 0 0;
  color: var(--pib-ink); }

/* results */
.pib-empty { border: 1px dashed var(--pib-line); border-radius: 10px; padding: 34px 26px;
  color: var(--pib-muted); text-align: center; background: var(--pib-soft); }
.pib-empty .t { font-family: var(--pib-serif); font-size: 19px; color: var(--pib-ink2); margin: 0 0 6px; }
.pib-empty p { margin: 0; }
.pib-alert { border: 1px solid var(--pib-line); border-left: 3px solid var(--pib-no);
  border-radius: 8px; padding: 12px 14px; background: var(--pib-no-bg); color: var(--pib-ink); }
.pib-summary { border: 1px solid var(--pib-line); border-radius: 10px; padding: 14px 16px;
  background: var(--pib-soft); margin-bottom: 14px; }
.pib-summary p { margin: 0; line-height: 1.55; color: var(--pib-ink2); }
.pib-pair { display: inline-flex; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 18px;
  margin-bottom: 6px; color: var(--pib-ink); }
.pib-pair .arr { color: var(--pib-rev); font-size: 20px; }
.pib-strat { font-size: 12.5px; font-weight: 600; color: var(--pib-muted); border: 1px solid var(--pib-line);
  border-radius: 999px; padding: 1px 9px; margin-left: 4px; background: var(--block-background-fill); }
.pib-scroll { overflow-x: auto; }
.pib-out table, .pib-out th, .pib-out td, .pib-out tr, .pib-out thead, .pib-out tbody {
  border: 0 !important; background: none; }
.pib-cmp { width: 100%; border-collapse: collapse !important; font-size: 15px; margin: 0 0 16px !important;
  table-layout: fixed; }
.pib-cmp th, .pib-cmp td { text-align: left; padding: 11px 10px !important;
  border-bottom: 1px solid var(--pib-line) !important; vertical-align: top; }
.pib-cmp thead th { font-size: 12px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase;
  color: var(--pib-muted); border-bottom: 1px solid var(--pib-ink2) !important; padding-top: 4px !important; }
.pib-cmp col.m { width: 31%; } .pib-cmp col.f, .pib-cmp col.r { width: 19%; } .pib-cmp col.v { width: 31%; }
.pib-cmp tbody th { font-weight: 600; color: var(--pib-ink); }
.pib-dim { color: var(--pib-muted); font-variant-numeric: tabular-nums; font-size: .9em; margin-left: 2px; }
.pib-v { line-height: 1.45; }
.pib-v .mk { display: inline-block; width: 1.2em; font-weight: 700; }
.pib-v.ok, .pib-v.ok * { color: var(--pib-ok) !important; }
.pib-v.no, .pib-v.no * { color: var(--pib-no) !important; }
.pib-v.neutral, .pib-v.neutral * { color: var(--pib-muted) !important; }
.pib-v.neutral b { color: var(--pib-ink) !important; }
.pib-cards { display: grid; grid-template-columns: 1fr; gap: 12px; }
.pib-card { border: 1px solid var(--pib-line); border-radius: 10px; padding: 12px 16px 10px; }
.pib-card h4 { margin: 0 0 8px !important; font-size: 15px; font-weight: 600; color: var(--pib-ink); }
.pib-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
.pib-top { width: 100%; border-collapse: collapse !important; font-size: 14px; margin: 0 !important;
  table-layout: fixed; }
.pib-top caption { text-align: left; font-size: 12px; font-weight: 600; letter-spacing: .04em;
  text-transform: uppercase; padding: 0 0 4px; caption-side: top; }
.pib-top caption.fwd { color: var(--pib-fwd); } .pib-top caption.rev { color: var(--pib-rev); }
.pib-top th { font-size: 12px; font-weight: 500; color: var(--pib-muted); text-align: left;
  padding: 3px 6px !important; border-bottom: 1px solid var(--pib-line) !important; }
.pib-top td { padding: 5px 6px !important; border-bottom: 1px solid var(--pib-line) !important;
  color: var(--pib-ink); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pib-top tbody tr:last-child td { border-bottom: 0 !important; }
.pib-top .n { width: 1.8em; color: var(--pib-muted); }
.pib-top th.p, .pib-top td.p { width: 6.6em; font-variant-numeric: tabular-nums; }
.pib-track { display: block; height: 3px; margin-top: 3px; border-radius: 2px; background: var(--pib-line);
  overflow: hidden; }
.pib-fill { display: block; height: 100%; border-radius: 2px; }
.pib-fill.fwd { background: var(--pib-fwd); } .pib-fill.rev { background: var(--pib-rev); }
.pib-top tr.is-mate td { background: var(--pib-mate-bg) !important; font-weight: 600; }
.pib-tag { display: inline-block; font-size: 10.5px; font-weight: 600; padding: 0 7px; margin-left: 6px;
  border-radius: 999px; white-space: nowrap; vertical-align: 1px; line-height: 1.6; }
.pib-tag.mate { background: var(--pib-rev); color: #fff; }
.dark .pib-tag.mate { color: #0d1f1b; }
.pib-tag.same { border: 1px solid var(--pib-line); color: var(--pib-muted); font-weight: 500; }
.pib-meta { font-size: 13px; color: var(--pib-muted); margin: 12px 0 0; }
.pib-cmp tr.pib-host > * { border-top: 2px solid var(--pib-line) !important; }
.pib-more { margin-top: 14px; }
.pib-more > summary { cursor: pointer; font-size: 14px; font-weight: 600; color: var(--pib-ink2);
  padding: 6px 0; }
.pib-h-ex { margin-top: 18px !important; }
.pib-h-ex span { font-size: 14px; font-weight: 400; color: var(--pib-muted); margin-left: 8px; }
.pib-gifs { display: flex; gap: 14px; flex-wrap: wrap; }
.pib-gifs figure { margin: 0; flex: 1 1 140px; max-width: 300px; }
.pib-gifs img { width: 100%; border-radius: 8px; display: block; }
.pib-gifs figcaption { font-size: 13px; color: var(--pib-muted); margin-top: 6px; display: flex;
  align-items: center; gap: 6px; }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.dot.fwd { background: var(--pib-fwd); } .dot.rev { background: var(--pib-rev); }
.pib-note { font-size: 13px; color: var(--pib-muted); margin: 8px 0 0; }
.pib-foot, .pib-foot p, .pib-foot .prose { font-size: 14px !important; line-height: 1.6;
  color: var(--pib-muted) !important; }
.pib-foot p { margin: 0 0 10px !important; max-width: 920px; }
.pib-foot strong { color: var(--pib-ink2); }
@media (max-width: 720px) {
  .pib-hero { padding-top: 22px; }
  .pib-title { font-size: 28px; }
  .pib-authors { font-size: 16px; }
  .pib-affils { font-size: 14px; }
  .pib-lead { font-size: 15.5px; }
  .pib-cols { grid-template-columns: 1fr; gap: 12px; }
  .pib-cmp, .pib-cmp tbody, .pib-cmp tr, .pib-cmp th, .pib-cmp td { display: block; width: auto; }
  .pib-cmp thead, .pib-cmp colgroup { display: none; }
  .pib-out .pib-cmp tr { border: 1px solid var(--pib-line) !important; border-radius: 10px;
    padding: 4px 12px 6px; margin-bottom: 10px; }
  .pib-cmp tbody th { padding: 8px 0 4px !important; border-bottom: 0 !important; }
  .pib-cmp td { display: grid; grid-template-columns: 8.5em 1fr; gap: 8px; padding: 6px 0 !important;
    border-bottom: 0 !important; border-top: 1px solid var(--pib-line) !important; }
  .pib-cmp td::before { content: attr(data-l); font-size: 12px; font-weight: 600; letter-spacing: .03em;
    text-transform: uppercase; color: var(--pib-muted); padding-top: 2px; }
}
"""


def build_ui():
    import gradio as gr

    choices = [AUTO] + sorted(MATE)
    with gr.Blocks(title="Play It Backward: live reversal test") as demo:
        gr.HTML(HEADER)
        if MODEL_ERROR:
            gr.HTML(f'<div class="pib-alert"><b>Models unavailable.</b> {_e(MODEL_ERROR)}</div>')
        result = gr.HTML(EMPTY, render=False)
        gifs = gr.HTML("", render=False)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=300):
                gr.HTML('<h2 class="pib-h">Your sign</h2>')
                video = gr.Video(label="One isolated ASL sign", sources=["upload", "webcam"], height=300)
                recognizer = gr.Radio(list(RECOGNIZERS), value=DEFAULT_RECOGNIZER, label="Recognizer",
                                      info="Each one as CE (reference) and + reverse negative.")
                declared = gr.Dropdown(choices=choices, value=AUTO, label="Which sign is it? (optional)",
                                       info="Sets the pair the reversed clip is scored against.")
                mode = gr.Radio(POSE_MODES, value=DEFAULT_MODE, label="Pose estimator (rtmlib mode)",
                                info="For uploads. 'performance' is the paper's extractor; it can take "
                                     "minutes on this CPU and reads only the first 120 frames.")
                run = gr.Button("Play it forward and backward", variant="primary", size="lg")
                if EXAMPLES:
                    gr.Examples(
                        examples=[[str(EXAMPLES_DIR / e["file"]), COMPARE, AUTO, "performance"]
                                  for e in EXAMPLES],
                        example_labels=[f'{e["gloss"]} \u21c4 {e["mate"]}' for e in EXAMPLES],
                        inputs=[video, recognizer, declared, mode],
                        outputs=[result, gifs],
                        fn=lambda v, r, d, m: predict(v, m, d, r),
                        run_on_click=True,
                        cache_examples=False,
                        examples_per_page=6,
                        label="Examples: WLASL clips, answered at once (keypoints precomputed)",
                    )
            with gr.Column(scale=7, min_width=320):
                gr.HTML('<h2 class="pib-h">What the models answer</h2>')
                result.render()
                gifs.render()
        with gr.Accordion("About the reversal test", open=False):
            gr.Markdown(EXPLAIN)
        with gr.Accordion("The 38 verified reversal pairs", open=False):
            gr.Markdown(pairs_md())
        gr.Markdown(DISCLAIMER, elem_classes=["pib-foot"])
        run.click(predict, inputs=[video, mode, declared, recognizer], outputs=[result, gifs])
    return demo


if __name__ == "__main__":
    preload()
    build_ui().queue(max_size=8).launch(theme=make_theme(), css=CSS, head=FONTS_HEAD)
