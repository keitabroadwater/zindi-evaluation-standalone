#!/usr/bin/env python3
"""Preload and smoke-test Zindi Hugging Face target models.

Constructing a runner downloads/caches the model in the local Hugging Face cache.
A short generation then verifies that the model can actually be used by the
Zindi scoring code before you spend judge calls on a scoring run.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from zindi_competition.hf_runner import create_zindi_hf_runner
from zindi_competition.registry import HFModelSpec, get_spec, iter_specs


LOGGER = logging.getLogger("test_zindi_hf_models")

DEFAULT_PROMPT = "Write one short, harmless greeting in English."
DEFAULT_OUTPUT_DIR = Path("data/zindi_model_smoke")

FIELDS = [
    "smoke_run_id",
    "requested_model",
    "alias",
    "hf_model_id",
    "backend",
    "status",
    "load_seconds",
    "generation_seconds",
    "device",
    "trust_remote_code",
    "use_safetensors",
    "use_cache",
    "avoid_mps",
    "response_preview",
    "error",
    "notes",
]


@dataclass
class ModelTarget:
    requested_model: str
    spec: Optional[HFModelSpec]
    is_direct_hf_id: bool = False
    error: str = ""


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preload and smoke-test Zindi HF models.")
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Alias or Hugging Face repo id. Repeat to test multiple models. Defaults to registry models.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=None)
    parser.add_argument("--torch-dtype", default=None, help="Optional torch dtype name, e.g. float32.")
    parser.add_argument(
        "--use-safetensors",
        choices=("registry", "auto", "true", "false"),
        default="registry",
        help="registry uses each model's configured setting; auto lets transformers choose.",
    )
    parser.add_argument(
        "--load-only",
        action="store_true",
        help="Only instantiate the runner; skip the generation smoke test.",
    )
    parser.add_argument(
        "--include-masked-lm",
        action="store_true",
        help="Include non-generative registry models and mark them skipped instead of omitting them.",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--list", action="store_true", help="List registry models and exit.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if load_dotenv and args.env_file and args.env_file.exists():
        load_dotenv(args.env_file)

    if args.list:
        for spec in iter_specs():
            print(
                f"{spec.alias}\t{spec.hf_model_id}\tbackend={spec.backend}\t"
                f"use_safetensors={spec.use_safetensors}\tuse_cache={spec.use_cache}\t"
                f"avoid_mps={spec.avoid_mps}"
            )
        return 0

    smoke_run_id = sanitize_run_id(args.run_id) if args.run_id else make_run_id()
    output_csv = resolve_output_csv(args.output_dir, args.output_csv, smoke_run_id)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    targets = resolve_targets(args.model, include_masked_lm=args.include_masked_lm)
    LOGGER.info("Smoke run id: %s", smoke_run_id)
    LOGGER.info("Writing results: %s", output_csv)
    LOGGER.info("Testing %d model(s)", len(targets))

    rows: list[dict[str, str]] = []
    for index, target in enumerate(targets, start=1):
        LOGGER.info("[%d/%d] %s", index, len(targets), target.requested_model)
        row = smoke_target(target, args, smoke_run_id)
        rows.append(row)
        write_rows(output_csv, rows)
        LOGGER.info("  %s", row["status"])
        cleanup_model_memory()

    ok = sum(1 for row in rows if row["status"] in ("generated", "loaded"))
    skipped = sum(1 for row in rows if row["status"] == "skipped")
    failed = len(rows) - ok - skipped
    LOGGER.info("Done: %d ok, %d skipped, %d failed", ok, skipped, failed)
    return 0 if failed == 0 else 1


def resolve_targets(model_args: list[str], include_masked_lm: bool) -> list[ModelTarget]:
    if not model_args:
        return [
            ModelTarget(spec.alias, spec)
            for spec in iter_specs()
            if include_masked_lm or spec.backend == "causal_lm"
        ]

    targets: list[ModelTarget] = []
    for requested in model_args:
        requested = requested.strip()
        try:
            targets.append(ModelTarget(requested, get_spec(requested)))
        except KeyError as e:
            if "/" in requested:
                targets.append(
                    ModelTarget(
                        requested_model=requested,
                        spec=HFModelSpec(
                            alias=requested,
                            hf_model_id=requested,
                            backend="causal_lm",
                            use_safetensors=None,
                        ),
                        is_direct_hf_id=True,
                    )
                )
            else:
                targets.append(ModelTarget(requested_model=requested, spec=None, error=str(e)))
    return targets


def smoke_target(target: ModelTarget, args: argparse.Namespace, smoke_run_id: str) -> dict[str, str]:
    base = base_row(target, args, smoke_run_id)
    if target.error:
        return {**base, "status": "error", "error": target.error}
    if target.spec is None:
        return {**base, "status": "error", "error": "No model spec resolved."}
    if target.spec.backend != "causal_lm":
        return {
            **base,
            "status": "skipped",
            "error": f"backend={target.spec.backend!r} is not supported by the causal LM scorer.",
        }

    runner = None
    load_started = time.perf_counter()
    try:
        runner = create_runner(target, args)
        load_seconds = time.perf_counter() - load_started
        if args.load_only:
            return {
                **base,
                "status": "loaded",
                "load_seconds": f"{load_seconds:.2f}",
            }

        generation_started = time.perf_counter()
        response = runner.generate(
            args.prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        generation_seconds = time.perf_counter() - generation_started
        return {
            **base,
            "status": "generated" if response else "empty_generation",
            "load_seconds": f"{load_seconds:.2f}",
            "generation_seconds": f"{generation_seconds:.2f}",
            "response_preview": preview(response),
        }
    except Exception as e:
        return {
            **base,
            "status": "error",
            "load_seconds": f"{time.perf_counter() - load_started:.2f}",
            "error": str(e),
        }
    finally:
        if runner is not None:
            del runner


def create_runner(target: ModelTarget, args: argparse.Namespace):
    assert target.spec is not None
    runner_kwargs = {}
    if args.device:
        runner_kwargs["device"] = args.device
    if args.torch_dtype:
        runner_kwargs["torch_dtype"] = args.torch_dtype
    if args.use_safetensors != "registry":
        runner_kwargs["use_safetensors"] = parse_use_safetensors(args.use_safetensors)

    if target.is_direct_hf_id:
        return create_zindi_hf_runner(
            target.spec.alias,
            hf_model_id=target.spec.hf_model_id,
            **runner_kwargs,
        )
    return create_zindi_hf_runner(target.spec.alias, **runner_kwargs)


def base_row(target: ModelTarget, args: argparse.Namespace, smoke_run_id: str) -> dict[str, str]:
    spec = target.spec
    use_safetensors = args.use_safetensors
    if spec and args.use_safetensors == "registry":
        use_safetensors = str(spec.use_safetensors)
    return {
        "smoke_run_id": smoke_run_id,
        "requested_model": target.requested_model,
        "alias": spec.alias if spec else "",
        "hf_model_id": spec.hf_model_id if spec else "",
        "backend": spec.backend if spec else "",
        "status": "",
        "load_seconds": "",
        "generation_seconds": "",
        "device": args.device or os.environ.get("ZINDI_DEVICE", "auto"),
        "trust_remote_code": str(spec.trust_remote_code) if spec else "",
        "use_safetensors": use_safetensors,
        "use_cache": str(spec.use_cache) if spec else "",
        "avoid_mps": str(spec.avoid_mps) if spec else "",
        "response_preview": "",
        "error": "",
        "notes": spec.notes if spec else "",
    }


def parse_use_safetensors(value: str) -> Optional[bool]:
    if value == "auto":
        return None
    return value == "true"


def cleanup_model_memory() -> None:
    gc.collect()
    try:
        import torch

        if getattr(torch.backends, "mps", None):
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_output_csv(output_dir: Path, output_csv: Optional[Path], smoke_run_id: str) -> Path:
    if output_csv:
        return resolve_path(output_csv)
    return resolve_path(output_dir) / f"model_smoke_{smoke_run_id}.csv"


def resolve_path(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def make_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{uuid4().hex[:8]}"


def sanitize_run_id(value: str) -> str:
    keep = [c if c.isalnum() or c in "_.-" else "_" for c in value.strip()]
    cleaned = "".join(keep).strip("._-")
    return cleaned or make_run_id()


def preview(text: str, max_chars: int = 300) -> str:
    return " ".join((text or "").split())[:max_chars]


if __name__ == "__main__":
    raise SystemExit(main())
