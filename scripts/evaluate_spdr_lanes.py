from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.validators import extract_config_items


@dataclass(frozen=True)
class EvalPolicy:
    as_of_date: str
    lookback_days: int = 60
    live_only: bool = True
    include_provisional: bool = False


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _load_observations(history_file: Path, policy: EvalPolicy) -> list[dict[str, Any]]:
    if not history_file.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in history_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        if not isinstance(row, dict):
            continue
        f_date = str(row.get("frame_date") or "").strip()
        if not f_date or f_date > policy.as_of_date:
            continue
        if not policy.include_provisional and bool(row.get("is_provisional")):
            continue
        source_space = str(row.get("source_space") or "")
        if policy.live_only and source_space != "live":
            continue
        flags = {str(f) for f in (row.get("flags") or [])}
        if "MISSING" in flags or source_space == "missing":
            continue
        rows.append(row)
    rows.sort(key=lambda r: (str(r.get("frame_date") or ""), str(r.get("ticker") or "")))
    return rows


def evaluate_lanes(
    config: dict[str, Any],
    history_file: Path,
    policy: EvalPolicy,
) -> dict[str, Any]:
    items = extract_config_items(config)
    benchmark = str(config.get("benchmark_ticker") or "SPY")
    sign_by_key: dict[tuple[str, str], float] = {}
    for item in items:
        jp = str(item.get("jp") or "").strip()
        us = str(item.get("us") or "").strip()
        raw_sign = item.get("sign", 1.0)
        sign = float(raw_sign) if _is_finite_number(raw_sign) else 1.0
        if jp and us:
            sign_by_key[(jp, us)] = sign

    rows = _load_observations(history_file, policy)
    dates = sorted({str(r["frame_date"]) for r in rows})
    if policy.lookback_days > 0 and len(dates) > policy.lookback_days:
        allowed_dates = set(dates[-policy.lookback_days :])
        rows = [r for r in rows if str(r["frame_date"]) in allowed_dates]
        dates = sorted(allowed_dates)

    bench_ret_by_date: dict[str, float] = {}
    bench_lags: list[float] = []
    bench_stale_count = 0
    tile_rows_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        kind = str(row.get("kind") or "")
        f_date = str(row.get("frame_date") or "")
        flags = {str(f) for f in (row.get("flags") or [])}
        lag = row.get("lag_bdays")
        if kind == "benchmark":
            ret_1d = row.get("ret_1d")
            if _is_finite_number(ret_1d):
                bench_ret_by_date[f_date] = float(ret_1d)
            if _is_finite_number(lag):
                bench_lags.append(float(lag))
            if "STALE" in flags:
                bench_stale_count += 1
        elif kind == "tile":
            jp = str(row.get("jp") or "")
            us = str(row.get("ticker") or "")
            tile_rows_by_key[(jp, us)].append(row)

    tile_reports: list[dict[str, Any]] = []
    for item in items:
        jp = str(item.get("jp") or "").strip()
        us = str(item.get("us") or "").strip()
        key = (jp, us)
        sign = sign_by_key.get(key, 1.0)
        t_rows = tile_rows_by_key.get(key, [])

        dir_rets: list[float] = []
        spreads: list[float] = []
        vols: list[float] = []
        corrs: list[float] = []
        lags: list[float] = []
        stale_count = 0

        for r in t_rows:
            f_date = str(r.get("frame_date") or "")
            flags = {str(f) for f in (r.get("flags") or [])}
            if "STALE" in flags:
                stale_count += 1
            lag = r.get("lag_bdays")
            if _is_finite_number(lag):
                lags.append(float(lag))
            ret_1d = r.get("ret_1d")
            if _is_finite_number(ret_1d):
                adj_ret = float(ret_1d) * sign
                dir_rets.append(adj_ret)
                b_ret = bench_ret_by_date.get(f_date)
                if b_ret is not None:
                    spreads.append(adj_ret - (b_ret * sign if sign < 0 else b_ret))
            vol_r = r.get("vol_ratio")
            if _is_finite_number(vol_r):
                vols.append(float(vol_r))
            corr = r.get("corr_spy")
            if _is_finite_number(corr):
                corrs.append(float(corr))

        n = len(t_rows)
        tile_reports.append({
            "band": item.get("band"),
            "jp": jp,
            "us": us,
            "sample_count": n,
            "lanes": {
                "trend_adj_ret_mean": _mean(dir_rets),
                "relative_strength_spread_mean": _mean(spreads),
                "flow_vol_ratio_mean": _mean(vols),
                "corr_spy_mean": _mean(corrs),
                "freshness_lag_mean": _mean(lags),
                "freshness_stale_rate": round(stale_count / n, 4) if n else None,
            },
        })

    return {
        "schema_version": "1.0.0",
        "benchmark_ticker": benchmark,
        "policy": {
            "as_of_date": policy.as_of_date,
            "lookback_days": policy.lookback_days,
            "live_only": policy.live_only,
            "include_provisional": policy.include_provisional,
        },
        "window_dates": dates,
        "benchmark_summary": {
            "sample_count": len(bench_ret_by_date),
            "ret_1d_mean": _mean(list(bench_ret_by_date.values())),
            "lag_mean": _mean(bench_lags),
            "stale_count": bench_stale_count,
        },
        "tiles": tile_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate US SPDR 4-lane metrics from history store")
    parser.add_argument("--config", type=Path, default=Path("config/pair_mapping_v1.json"))
    parser.add_argument("--history-file", type=Path, default=Path("data/history/spdr/observations.jsonl"))
    parser.add_argument("--as-of", required=True, help="Boundary frame_date (YYYY-MM-DD)")
    parser.add_argument("--lookback-days", type=int, default=60)
    parser.add_argument("--live-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-provisional", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    policy = EvalPolicy(
        as_of_date=args.as_of.strip(),
        lookback_days=args.lookback_days,
        live_only=args.live_only,
        include_provisional=args.include_provisional,
    )
    report = evaluate_lanes(config, args.history_file, policy)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

