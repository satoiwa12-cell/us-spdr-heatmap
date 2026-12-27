from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

DATE_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.json$")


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
    args = parser.parse_args()

    dataset = json.loads(args.input.read_text(encoding="utf-8"))
    args.archive_dir.mkdir(parents=True, exist_ok=True)

    date_str = _extract_date(dataset)
    snap_path = args.archive_dir / f"{date_str}.json"
    snap_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rebuild_index(args.archive_dir, keep_days=args.keep_days, prune_old=args.prune_old)
    print(f"Archived {snap_path} and updated {args.archive_dir / 'index.json'}")


if __name__ == "__main__":
    main()
