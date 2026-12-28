from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LANE_KEYS: tuple[str, ...] = ("1d", "3d", "5d", "20d")
VALID_STATUSES: set[str] = {
    "PRIMARY_OBSERVE",
    "SECONDARY",
    "HOLD_RECHECK",
    "INSUFFICIENT_DATA",
}


def _finite_or_none(value: Any, digits: int = 4) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val):
        return None
    return round(val, digits)


def build_walkforward_summary(
    report: dict[str, Any],
    *,
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")

    raw_lanes = report.get("lanes")
    if not isinstance(raw_lanes, dict):
        raise ValueError("report.lanes is missing or invalid")

    lanes_out: dict[str, dict[str, Any]] = {}
    for key in LANE_KEYS:
        src = raw_lanes.get(key)
        if not isinstance(src, dict):
            lanes_out[key] = {
                "status": "INSUFFICIENT_DATA",
                "folds": 0,
                "corr": None,
                "hit_rate": None,
                "rmse": None,
            }
            continue

        status = str(src.get("status") or "INSUFFICIENT_DATA")
        if status not in VALID_STATUSES:
            status = "INSUFFICIENT_DATA"

        folds_raw = src.get("folds_count")
        folds = int(folds_raw) if isinstance(folds_raw, (int, float)) and not isinstance(folds_raw, bool) else 0

        lanes_out[key] = {
            "status": status,
            "folds": max(0, folds),
            "corr": _finite_or_none(src.get("overall_corr"), 4),
            "hit_rate": _finite_or_none(src.get("overall_hit_rate"), 4),
            "rmse": _finite_or_none(src.get("overall_rmse"), 6),
        }

    summary_block = report.get("lane_status_summary")
    recommended = None
    if isinstance(summary_block, dict):
        rec_raw = summary_block.get("recommended_primary_lane")
        if isinstance(rec_raw, str) and rec_raw in LANE_KEYS:
            recommended = rec_raw

    date_range_raw = report.get("date_range")
    date_range = (
        [date_range_raw[0], date_range_raw[1]]
        if isinstance(date_range_raw, list) and len(date_range_raw) == 2
        else [None, None]
    )

    excluded_raw = report.get("excluded_tickers")
    excluded = sorted({str(x).strip() for x in excluded_raw if str(x).strip()}) if isinstance(excluded_raw, list) else ["JPN"]

    ts = generated_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": ts,
        "benchmark": str(report.get("benchmark") or "SPY"),
        "excluded": excluded,
        "date_range": date_range,
        "calendar_rows": int(report.get("calendar_rows") or 0),
        "recommended_primary_lane": recommended,
        "lanes": lanes_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish compact SPDR walk-forward summary for UI")
    parser.add_argument("--input", type=Path, default=Path("artifacts/spdr_walkforward/report.json"))
    parser.add_argument("--output", type=Path, default=Path("data/spdr_walkforward_summary.json"))
    args = parser.parse_args()

    report = json.loads(args.input.read_text(encoding="utf-8"))
    summary = build_walkforward_summary(report)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.output.with_suffix(args.output.suffix + ".tmp")
    tmp_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(args.output)
    print(f"Published {args.output} (recommended={summary['recommended_primary_lane']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

