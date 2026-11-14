"""Set a Space's HF_TOKEN secret from a read-only token kept in a local .env.

A Space that downloads files from private repos needs a token that can read them. This copies
HF_READ_TOKEN (one read-only token, reusable across projects) into the Space secret HF_TOKEN, using
the write token HUGGINGFACE_TOKEN only to authenticate the call. Neither token is printed.

    python hf/set_space_secret.py --env /path/to/.env [--space OWNER/SPACE] [--reads OWNER/REPO ...]
                                  [--check-only]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

SPACE = "CristianLazoQuispe/play-it-backward"
MODELS_REPO = "CristianLazoQuispe/play-it-backward-models"


def read_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env", type=Path, default=Path(".env"))
    ap.add_argument("--space", default=SPACE, help="Space that receives the secret")
    ap.add_argument("--reads", nargs="*", default=[MODELS_REPO],
                    help="model repos the Space must be able to read (checked before setting)")
    ap.add_argument("--check-only", action="store_true", help="validate the read token, set nothing")
    args = ap.parse_args(argv)

    env = read_env(args.env)
    read_tok, write_tok = env.get("HF_READ_TOKEN", ""), env.get("HUGGINGFACE_TOKEN", "")
    if not read_tok.startswith("hf_"):
        print("HF_READ_TOKEN is missing or not an hf_ token in", args.env)
        return 1

    reader = HfApi(token=read_tok)
    # it must read the private repos the Space depends on ...
    for repo in args.reads:
        reader.model_info(repo)
        print("read token: can read", repo)
    # ... and should not be the write token
    if read_tok == write_tok:
        print("HF_READ_TOKEN equals the write token; create a separate read-only token")
        return 1
    role = str(reader.whoami().get("auth", {}).get("accessToken", {}).get("role", "")).lower()
    if role == "write":
        print("HF_READ_TOKEN has write permission; create a token of type Read")
        return 1
    print("read token role:", role or "fine-grained")
    if args.check_only:
        return 0

    if not write_tok.startswith("hf_"):
        print("HUGGINGFACE_TOKEN (write) is missing in", args.env)
        return 1
    api = HfApi(token=write_tok)
    api.add_space_secret(args.space, "HF_TOKEN", read_tok, description="read-only token for private repos")
    api.restart_space(args.space)
    print("secret HF_TOKEN set on", args.space, "and the Space restarted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
