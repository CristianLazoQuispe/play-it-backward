#!/usr/bin/env python3
"""Forward top-5 against reversed top-5, one clip per line, for one gloss.

    python inference/example_01_one_gloss.py --gloss LEND
    python inference/example_01_one_gloss.py --gloss LEND --model baseline-379
    python inference/example_01_one_gloss.py --gloss PROMOTE --expect DEMOTE --split val
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import playbackward_inference as M  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gloss", required=True, help="the sign to inspect, e.g. LEND")
    parser.add_argument("--expect", help="the gloss the reverse is expected to resemble, e.g. BORROW")
    parser.add_argument("--model", default="revneg-379",
                        help=f"one of: {', '.join(sorted(M.MODELS))}")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    net, vocab = M.load_model(args.model, device=args.device)
    glosses = [args.gloss] if not args.expect else [args.gloss, args.expect]
    clips = M.load_clips(split=args.split, glosses=glosses, device=args.device)
    target = args.gloss.strip().upper()
    keep = [i for i in range(len(clips)) if vocab[int(clips.labels[i])] == target]

    forward = M.predict(net, clips)
    reversed_ = M.predict(net, M.reverse(clips))
    f_top = M.top_k(forward, vocab, args.k)
    r_top = M.top_k(reversed_, vocab, args.k)
    expect_rank = M.rank_of(reversed_, vocab, args.expect) if args.expect else None

    print(f"\n{target}: {len(keep)} clips in the {args.split} split, model {args.model}\n")
    for i in keep:
        print(f"  clip {Path(clips.names[i]).name}")
        print("    forward  " + "  ".join(f"{g} {p:.3f}" for g, p in f_top[i]))
        print("    reversed " + "  ".join(f"{g} {p:.3f}" for g, p in r_top[i]))
        if expect_rank is not None:
            rank = int(expect_rank[i])
            note = "" if rank <= args.k else f"   (outside the top-{args.k} shown above)"
            print(f"    {args.expect.upper()} is rank {rank} of {len(vocab)} when reversed{note}")
        print()

    same = sum(f_top[i][0][0] == r_top[i][0][0] for i in keep)
    print(f"  the answer is UNCHANGED by reversal on {same} of {len(keep)} clips")
    if args.expect:
        in_k = sum(int(expect_rank[i]) <= args.k for i in keep)
        print(f"  {args.expect.upper()} enters the reversed top-{args.k} on {in_k} of {len(keep)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
