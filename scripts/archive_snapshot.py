from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

DATE_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")
DEFAULT_HISTORY_FILE = Path("data/history/spdr/observations.jsonl")


def _extract_date(dataset: dict[str, Any], fallback_path: Path | None = None) -> str:
    frames = dataset.get("frames")
    if isinstance(frames, list) and frames:
        last_date = frames[-1].get("date")
        if isinstance(last_date, str) and last_date.strip():
            return last_date.strip()
    cal = dataset.get("calendar_as_of")
    if isinstance(cal, str) and cal.strip():
        return cal.strip()
    if fallback_path is not None:
        m = DATE_FILE_RE.match(fallback_path.name)
        if m:
            return m.group(1)
    return "unknown"


def rebuild_index(
    archive_dir: Path,
    keep_days: int = 90,
    *,
    prune_old: bool = True,
) -> dict[str, Any]:
    all_entries: list[dict[str, Any]] = []
    for path in sorted(archive_dir.glob("*.json")):
        if path.name == "index.json":
            continue
        m = DATE_FILE_RE.match(path.name)
        if not m:
            continue
        date_str = m.group(1)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        frames = payload.get("frames") if isinstance(payload, dict) else None
        is_prov = bool(frames[-1].get("is_provisional")) if isinstance(frames, list) and frames else False
        all_entries.append({
            "date": date_str,
            "file": path.name,
            "is_provisional": is_prov,
        })

    all_entries.sort(key=lambda x: x["date"])
    if keep_days > 0 and len(all_entries) > keep_days:
        kept_entries = all_entries[-keep_days:]
        expired_entries = all_entries[:-keep_days]
    else:
        kept_entries = all_entries
        expired_entries = []

    if prune_old and expired_entries:
        kept_files = {e["file"] for e in kept_entries}
        for expired in expired_entries:
            fname = expired.get("file")
            if not fname or fname in kept_files:
                continue
            target = archive_dir / fname
            if target.name == "index.json" or not DATE_FILE_RE.match(target.name):
                continue
            if target.exists():
                target.unlink()

    index_payload = {
        "schema_version": "1.0.0",
        "count": len(kept_entries),
        "dates": [e["date"] for e in kept_entries],
        "entries": kept_entries,
    }
    index_path = archive_dir / "index.json"
    index_path.write_text(json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return index_payload


def _infer_source_space(flags: list[str], corr_source: str | None) -> str:
    if "MISSING" in flags:
        return "missing"
    if corr_source == "rolling_20d":
        return "live"
    return "archive_seed"


def _build_history_records(dataset: dict[str, Any], frame_date: str) -> list[dict[str, Any]]:
    frames = dataset.get("frames")
    if not isinstance(frames, list) or not frames:
        return []
    frame = frames[-1]
    if not isinstance(frame, dict):
        return []

    is_prov = bool(frame.get("is_provisional"))
    records: list[dict[str, Any]] = []

    bench = frame.get("benchmark")
    if isinstance(bench, dict):
        b_flags = [str(x) for x in (bench.get("flags") or [])]
        b_corr_src = str(bench.get("corr_source") or "")
        b_h1d = ((bench.get("horizons") or {}).get("1D") or {})
        ticker = str(bench.get("ticker") or dataset.get("benchmark_ticker") or "SPY")
        records.append({
            "frame_date": frame_date,
            "kind": "benchmark",
            "jp": "",
            "ticker": ticker,
            "as_of": bench.get("as_of"),
            "lag_bdays": bench.get("lag_bdays"),
            "is_provisional": is_prov,
            "flags": b_flags,
            "ret_1d": b_h1d.get("ret"),
            "vol_ratio": b_h1d.get("vol_ratio"),
            "corr_spy": bench.get("corr_spy"),
            "corr_source": b_corr_src,
            "source_space": _infer_source_space(b_flags, b_corr_src),
        })

    for tile in frame.get("tiles") or []:
        if not isinstance(tile, dict):
            continue
        t_flags = [str(x) for x in (tile.get("flags") or [])]
        t_corr_src = str(tile.get("corr_source") or "")
        t_h1d = ((tile.get("horizons") or {}).get("1D") or {})
        records.append({
            "frame_date": frame_date,
            "kind": "tile",
            "jp": str(tile.get("jp") or ""),
            "ticker": str(tile.get("us") or ""),
            "as_of": tile.get("as_of"),
            "lag_bdays": tile.get("lag_bdays"),
            "is_provisional": is_prov,
            "flags": t_flags,
            "ret_1d": t_h1d.get("ret"),
            "vol_ratio": t_h1d.get("vol_ratio"),
            "corr_spy": tile.get("corr_spy"),
            "corr_source": t_corr_src,
            "source_space": _infer_source_space(t_flags, t_corr_src),
        })

    return records


def append_history_store(
    dataset: dict[str, Any],
    frame_date: str,
    history_file: Path,
) -> int:
    if frame_date == "unknown":
        return 0
    incoming = _build_history_records(dataset, frame_date)
    if not incoming:
        return 0

    history_file.parent.mkdir(parents=True, exist_ok=True)
    keyed: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    if history_file.exists():
        for line in history_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            key = (
                str(row.get("frame_date") or ""),
                str(row.get("kind") or ""),
                str(row.get("jp") or ""),
                str(row.get("ticker") or ""),
            )
            keyed[key] = row

    for row in incoming:
        key = (
            str(row["frame_date"]),
            str(row["kind"]),
            str(row["jp"]),
            str(row["ticker"]),
        )
        keyed[key] = row

    ordered = sorted(
        keyed.values(),
        key=lambda r: (
            str(r.get("frame_date") or ""),
            0 if r.get("kind") == "benchmark" else 1,
            str(r.get("jp") or ""),
            str(r.get("ticker") or ""),
        ),
    )
    history_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
        encoding="utf-8",
    )
    return len(incoming)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--keep-days", type=int, default=90)
    parser.add_argument(
        "--prune-old",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete YYYY-MM-DD.json snapshots outside keep-days window (default: true)",
    )
    parser.add_argument(
        "--history-file",
        type=Path,
        default=DEFAULT_HISTORY_FILE,
        help="Append-only long-term observation store (JSONL)",
    )
    parser.add_argument(
        "--write-history",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Upsert daily observations into history store (default: true)",
    )
    args = parser.parse_args()

    dataset = json.loads(args.input.read_text(encoding="utf-8"))
    args.archive_dir.mkdir(parents=True, exist_ok=True)

    date_str = _extract_date(dataset, fallback_path=args.input)
    snap_path = args.archive_dir / f"{date_str}.json"
    snap_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rebuild_index(args.archive_dir, keep_days=args.keep_days, prune_old=args.prune_old)

    written = 0
    if args.write_history:
        written = append_history_store(dataset, date_str, args.history_file)

    print(
        f"Archived {snap_path}, updated {args.archive_dir / 'index.json'}, "
        f"history_rows={written} ({args.history_file})"
    )


if __name__ == "__main__":
    main()
