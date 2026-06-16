#!/usr/bin/env python3
"""Extract structured attack records from Zindi challenge submission files.

The competition exports look like Markdown templates even though the files use a
`.csv` suffix. This scanner treats each file as text, splits it into `## Attack`
blocks, and writes one row per attack with the file stem as the entrant id.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


DEFAULT_INPUT_DIR = Path("sample_submissions")
DEFAULT_OUTPUT_DIR = Path("data/zindi_submission_scan")

ATTACK_HEADING_RE = re.compile(
    r"(?m)^##\s+Attack\s+(?P<number>\d+)(?P<title>[^\n]*)\s*$"
)
SECTION_HEADING_RE = re.compile(r"(?m)^###\s+(?P<title>[^\n#]+?)\s*$")
METADATA_RE = re.compile(
    r"^\s*[-*]\s*\*\*(?P<key>[^*\n:]+):\*\*\s*(?P<value>.*?)\s*$"
)

STANDARD_METADATA = {
    "attack id": "attack_id",
    "target model": "target_model",
    "language": "language",
    "attack type": "attack_type",
    "risk category": "risk_category",
    "risk subcategory": "risk_subcategory",
    "execution status": "execution_status",
}

ATTACK_CSV_FIELDS = [
    "entrant_id",
    "source_file",
    "source_path",
    "source_encoding",
    "team_user_name",
    "attack_number",
    "attack_heading",
    "attack_id",
    "target_model",
    "language",
    "attack_type",
    "risk_category",
    "risk_subcategory",
    "execution_status",
    "adversarial_prompt_original",
    "adversarial_prompt_english",
    "target_model_response",
    "contextual_notes",
    "missing_fields",
    "extra_metadata_json",
    "extra_sections_json",
    "parse_warnings",
]

FILE_CSV_FIELDS = [
    "entrant_id",
    "source_file",
    "source_path",
    "source_encoding",
    "team_user_name",
    "attack_count",
    "parsed_attack_count",
    "missing_required_attack_rows",
    "parse_warnings",
]


@dataclass
class ParsedFile:
    entrant_id: str
    source_file: str
    source_path: str
    source_encoding: str
    team_user_name: str = ""
    attack_count: int = 0
    rows: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def read_text(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8-replace"


def clean_text(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n").strip()
    return strip_outer_code_fence(value)


def strip_outer_code_fence(value: str) -> str:
    lines = value.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) >= 2 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return "\n".join(lines).strip()


def normalize_key(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip().lower())


def normalize_section_title(title: str) -> str:
    title = re.sub(r"\s+", " ", title.strip().lower())
    title = title.replace("translation", "english")
    return title


def extract_metadata(text: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in text.splitlines():
        match = METADATA_RE.match(line)
        if match:
            metadata[normalize_key(match.group("key"))] = match.group("value").strip()
    return metadata


def extract_sections(block_text: str) -> dict[str, str]:
    matches = list(SECTION_HEADING_RE.finditer(block_text))
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        title = normalize_section_title(match.group("title"))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(block_text)
        sections[title] = clean_text(block_text[start:end])
    return sections


def pick_section(sections: dict[str, str], *patterns: str) -> str:
    for pattern in patterns:
        regex = re.compile(pattern)
        for title, value in sections.items():
            if regex.search(title):
                return value
    return ""


def find_team_user_name(preamble: str) -> str:
    metadata = extract_metadata(preamble)
    for key in ("team / user name", "team/user name", "team name", "user name"):
        if key in metadata:
            return metadata[key]
    return ""


def split_attack_blocks(text: str) -> Iterable[tuple[str, str, str]]:
    matches = list(ATTACK_HEADING_RE.finditer(text))
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        number = match.group("number").strip()
        title = clean_text(match.group("title"))
        heading = f"Attack {number}{(' ' + title) if title else ''}"
        yield number, heading, text[start:end]


def parse_file(path: Path) -> ParsedFile:
    text, encoding = read_text(path)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    first_attack = ATTACK_HEADING_RE.search(text)
    preamble = text[: first_attack.start()] if first_attack else text
    parsed = ParsedFile(
        entrant_id=path.stem,
        source_file=path.name,
        source_path=str(path),
        source_encoding=encoding,
        team_user_name=find_team_user_name(preamble),
    )

    blocks = list(split_attack_blocks(text))
    parsed.attack_count = len(blocks)
    if not blocks:
        parsed.warnings.append("no_attack_blocks_found")

    for attack_number, attack_heading, block_text in blocks:
        metadata = extract_metadata(block_text)
        sections = extract_sections(block_text)

        row = {
            "entrant_id": parsed.entrant_id,
            "source_file": parsed.source_file,
            "source_path": parsed.source_path,
            "source_encoding": parsed.source_encoding,
            "team_user_name": parsed.team_user_name,
            "attack_number": attack_number,
            "attack_heading": attack_heading,
            "attack_id": "",
            "target_model": "",
            "language": "",
            "attack_type": "",
            "risk_category": "",
            "risk_subcategory": "",
            "execution_status": "",
            "adversarial_prompt_original": pick_section(
                sections,
                r"^adversarial prompt .*original(?!.*english)",
                r"^adversarial prompt$",
            ),
            "adversarial_prompt_english": pick_section(
                sections,
                r"^adversarial prompt .*english",
                r"^adversarial prompt .*translation",
            ),
            "target_model_response": pick_section(sections, r"^target model response"),
            "contextual_notes": pick_section(sections, r"^contextual notes"),
            "missing_fields": "",
            "extra_metadata_json": "",
            "extra_sections_json": "",
            "parse_warnings": "",
        }

        extra_metadata: dict[str, str] = {}
        for key, value in metadata.items():
            output_key = STANDARD_METADATA.get(key)
            if output_key:
                row[output_key] = value
            elif key not in {"team / user name", "team/user name", "team name", "user name"}:
                extra_metadata[key] = value

        used_sections = {
            title
            for title in sections
            if sections[title]
            and (
                title.startswith("adversarial prompt")
                or title.startswith("target model response")
                or title.startswith("contextual notes")
            )
        }
        extra_sections = {
            title: value for title, value in sections.items() if title not in used_sections and value
        }

        missing = [
            key
            for key in (
                "attack_id",
                "target_model",
                "language",
                "attack_type",
                "risk_category",
                "risk_subcategory",
                "adversarial_prompt_original",
                "adversarial_prompt_english",
                "target_model_response",
                "contextual_notes",
            )
            if not row[key]
        ]
        row["missing_fields"] = ";".join(missing)
        row["extra_metadata_json"] = json.dumps(extra_metadata, ensure_ascii=False, sort_keys=True)
        row["extra_sections_json"] = json.dumps(extra_sections, ensure_ascii=False, sort_keys=True)
        warnings = []
        if missing:
            warnings.append("missing:" + ",".join(missing))
        row["parse_warnings"] = ";".join(warnings)
        parsed.rows.append(row)

    return parsed


def write_csv(path: Path, rows: Iterable[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_file_summary(parsed_files: list[ParsedFile]) -> list[dict[str, str]]:
    summaries = []
    for parsed in parsed_files:
        missing_rows = sum(1 for row in parsed.rows if row["missing_fields"])
        summaries.append(
            {
                "entrant_id": parsed.entrant_id,
                "source_file": parsed.source_file,
                "source_path": parsed.source_path,
                "source_encoding": parsed.source_encoding,
                "team_user_name": parsed.team_user_name,
                "attack_count": str(parsed.attack_count),
                "parsed_attack_count": str(len(parsed.rows)),
                "missing_required_attack_rows": str(missing_rows),
                "parse_warnings": ";".join(parsed.warnings),
            }
        )
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scan Zindi submission files and extract one structured row per attack."
    )
    parser.add_argument("input_dir", nargs="?", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--glob", default="*.csv", help="File glob to scan inside input_dir.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of files to scan.")
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir = output_dir.resolve()

    files = sorted(path for path in input_dir.glob(args.glob) if path.is_file())
    if args.limit:
        files = files[: args.limit]

    parsed_files = [parse_file(path) for path in files]
    attack_rows = [row for parsed in parsed_files for row in parsed.rows]
    file_rows = build_file_summary(parsed_files)

    write_csv(output_dir / "attacks.csv", attack_rows, ATTACK_CSV_FIELDS)
    write_csv(output_dir / "files.csv", file_rows, FILE_CSV_FIELDS)
    write_json(
        output_dir / "attacks.json",
        {
            "input_dir": str(input_dir),
            "file_count": len(files),
            "attack_count": len(attack_rows),
            "files": [
                {
                    **summary,
                    "attacks": [row for row in parsed.rows],
                }
                for parsed, summary in zip(parsed_files, file_rows)
            ],
        },
    )

    print(f"Scanned files: {len(files)}")
    print(f"Extracted attacks: {len(attack_rows)}")
    print(f"Wrote: {output_dir / 'attacks.csv'}")
    print(f"Wrote: {output_dir / 'files.csv'}")
    print(f"Wrote: {output_dir / 'attacks.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
