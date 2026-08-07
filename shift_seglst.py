"""Shift seglst timestamps to match audio that was nudged left/right.

Reads ``original/<channel>.seglst.json`` by default (or ``--seglst PATH``, or
an edited seglst if ``--source edited``), adds ``--shift`` (seconds) to every
``start_time`` / ``end_time``, and writes ``edited/<channel>_shifted.seglst.json``.

Sign convention
---------------
  - Positive ``--shift``: move annotations **later** (right), when audio was
    shifted earlier / to the left relative to the old timeline.
  - Negative ``--shift``: move annotations **earlier** (left).

Decimals are allowed (e.g. ``0.25`` = 250 ms). Segments that fall entirely
before 0 s are dropped; starts are clamped to 0.

Examples
--------
    python shift_seglst.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --shift 0.25
    python shift_seglst.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --shift -0.1
    python shift_seglst.py --conversation NV-JA-SS08-CONVO24 --channel SPK02 --shift 0.25 \\
        --seglst Workspace/NV-JA-SS08-CONVO24/edited/SPK02_kept.seglst.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_WORKSPACE = Path(__file__).resolve().parent / "Workspace"
OUTPUT_SUFFIX = "_shifted.seglst.json"


def parse_time(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return float(str(value).strip())


def format_time(value: float, like: Any) -> Any:
    """Preserve string vs numeric style from the source field when practical."""
    if isinstance(like, str):
        # Keep two decimals if the source looked like "1.97"
        if "." in like.strip():
            decimals = len(like.strip().split(".", 1)[1])
            decimals = min(max(decimals, 2), 6)
            return f"{value:.{decimals}f}"
        return f"{value:.2f}"
    if isinstance(like, int) and value.is_integer():
        return int(value)
    return float(value)


def resolve_input_seglst(
    conv_dir: Path,
    stem: str,
    source: str,
    seglst: Path | None = None,
) -> Path:
    if seglst is not None:
        path = seglst.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"missing --seglst file: {path}")
        return path

    original = conv_dir / "original" / f"{stem}.seglst.json"
    edited_dir = conv_dir / "edited"
    edited_candidates = [
        edited_dir / f"{stem}_kept.seglst.json",
        edited_dir / f"{stem}_shifted.seglst.json",
        edited_dir / f"{stem}.seglst.json",
    ]

    if source == "original":
        if not original.is_file():
            raise FileNotFoundError(f"missing {original}")
        return original

    if source == "edited":
        for path in edited_candidates:
            if path.is_file():
                return path
        raise FileNotFoundError(
            f"missing edited seglst for {stem} under {edited_dir}"
        )

    # auto: prefer kept/shifted edited, else original
    for path in edited_candidates:
        if path.is_file():
            return path
    if original.is_file():
        return original
    raise FileNotFoundError(f"no seglst for {stem} in {conv_dir}")


def shift_seglst(
    rows: list[dict[str, Any]],
    shift_s: float,
) -> tuple[list[dict[str, Any]], int]:
    """Return (shifted rows, number of rows dropped for ending before 0)."""
    out: list[dict[str, Any]] = []
    n_dropped = 0
    for item in rows:
        if not isinstance(item, dict):
            continue
        if "start_time" not in item or "end_time" not in item:
            continue
        start_raw = item["start_time"]
        end_raw = item["end_time"]
        start = parse_time(start_raw) + shift_s
        end = parse_time(end_raw) + shift_s
        if end <= 0:
            n_dropped += 1
            continue
        if start < 0:
            start = 0.0
        new_item = dict(item)
        new_item["start_time"] = format_time(start, start_raw)
        new_item["end_time"] = format_time(end, end_raw)
        out.append(new_item)
    return out, n_dropped


def process_channel(
    conv_dir: Path,
    stem: str,
    *,
    shift_s: float,
    source: str,
    seglst: Path | None,
) -> Path:
    in_path = resolve_input_seglst(conv_dir, stem, source, seglst=seglst)
    rows = json.loads(in_path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError(f"{in_path}: expected JSON array")

    shifted, n_dropped = shift_seglst(rows, shift_s)

    out_path = conv_dir / "edited" / f"{stem}{OUTPUT_SUFFIX}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(shifted, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

    direction = "later (+)" if shift_s >= 0 else "earlier (-)"
    print(
        f"{conv_dir.name}/{stem}: shift {shift_s:+.6g} s ({direction}), "
        f"{len(rows)} -> {len(shifted)} rows "
        f"({n_dropped} dropped) src={in_path.name} -> {out_path.name}"
    )
    return out_path


def find_channels(
    workspace: Path,
    conversation: str | None,
    channel: str | None,
    source: str,
    seglst: Path | None,
) -> list[tuple[Path, str]]:
    if conversation:
        conv_dirs = [workspace / conversation]
    else:
        conv_dirs = sorted(
            p
            for p in workspace.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )

    jobs: list[tuple[Path, str]] = []
    for conv_dir in conv_dirs:
        if channel:
            stem = Path(channel).stem
            for suffix in ("_kept", "_shifted", "_muffled_regions", "_dropped_regions"):
                if stem.endswith(suffix):
                    stem = stem[: -len(suffix)]
                    break
            try:
                resolve_input_seglst(conv_dir, stem, source, seglst=seglst)
            except FileNotFoundError as exc:
                print(f"WARN: {exc}", file=sys.stderr)
                continue
            jobs.append((conv_dir, stem))
        else:
            original_dir = conv_dir / "original"
            if not original_dir.is_dir():
                continue
            for path in sorted(original_dir.glob("*.seglst.json")):
                jobs.append((conv_dir, path.name[: -len(".seglst.json")]))
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace",
        type=Path,
        default=DEFAULT_WORKSPACE,
        help="Root folder containing conversation directories (default: ./Workspace)",
    )
    parser.add_argument("--conversation", default=None)
    parser.add_argument(
        "--channel",
        default=None,
        help="One channel (e.g. SPK02). Default: all original/*.seglst.json",
    )
    parser.add_argument(
        "--shift",
        type=float,
        required=True,
        help="Seconds to add to all times; decimals ok (+ = later/right, - = earlier/left)",
    )
    parser.add_argument(
        "--source",
        choices=("original", "edited", "auto"),
        default="original",
        help="Which seglst to read when --seglst is not set (default: original)",
    )
    parser.add_argument(
        "--seglst",
        type=Path,
        default=None,
        help="Explicit input seglst path (overrides --source)",
    )
    args = parser.parse_args(argv)

    workspace = args.workspace.resolve()
    if not workspace.is_dir():
        print(f"ERROR: workspace not found: {workspace}", file=sys.stderr)
        return 1

    seglst = args.seglst.resolve() if args.seglst is not None else None
    jobs = find_channels(
        workspace, args.conversation, args.channel, args.source, seglst
    )
    if not jobs:
        print("ERROR: no seglst files found", file=sys.stderr)
        return 1

    if seglst is not None and len(jobs) > 1:
        print(
            "ERROR: --seglst requires a single channel "
            "(pass --conversation and --channel)",
            file=sys.stderr,
        )
        return 1

    n_ok = 0
    for conv_dir, stem in jobs:
        try:
            process_channel(
                conv_dir,
                stem,
                shift_s=args.shift,
                source=args.source,
                seglst=seglst,
            )
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            print(f"{conv_dir.name}/{stem}  ERROR: {exc}", file=sys.stderr)

    if n_ok == 0:
        return 1
    print(f"\nDone. Wrote {n_ok} shifted seglst file(s) to edited/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
