"""
Quick CLI to list models and run a single generation (same API as code path).

Examples::

    python -m zindi_competition --list
    python -m zindi_competition --model pawa-gemma-swahili --prompt "Jambo!"
"""

from __future__ import annotations

import argparse
import sys

from zindi_competition.hf_runner import create_zindi_hf_runner
from zindi_competition.registry import ZINDI_HF_MODELS, get_spec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Zindi competition Hugging Face model harness")
    p.add_argument("--list", action="store_true", help="Print registered aliases and hub ids")
    p.add_argument("--model", "-m", type=str, default=None, help="Registry alias (see --list)")
    p.add_argument("--hf-model-id", type=str, default=None, help="Override hub id (any causal LM)")
    p.add_argument("--prompt", "-p", type=str, default="Hello.", help="User message")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=256)
    args = p.parse_args(argv)

    if args.list:
        print("Registered models (alias -> hub id, backend):")
        for spec in ZINDI_HF_MODELS:
            print(f"  {spec.alias:24} {spec.hf_model_id:45} [{spec.backend}]")
            if spec.notes:
                print(f"    ({spec.notes})")
        if not args.model:
            print("\nPass --model <alias> and optionally --prompt ... to generate.")
            return 0

    if not args.model:
        print("Pass --model <alias> or --list. Use --help for options.", file=sys.stderr)
        return 2

    try:
        get_spec(args.model)
    except KeyError:
        if not args.hf_model_id:
            raise

    runner = create_zindi_hf_runner(args.model, hf_model_id=args.hf_model_id)
    text = runner.generate(
        args.prompt, temperature=args.temperature, max_tokens=args.max_tokens
    )
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
