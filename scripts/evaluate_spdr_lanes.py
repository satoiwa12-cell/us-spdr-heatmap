from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date as dt_date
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


def _parse_iso_date(value: Any) -> dt_date | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return dt_date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 4)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 4)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _load_all_rows_up_to(history_file: Path, as_of_date: str, include_provisional: bool) -> list[dict[str, Any]]:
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
        if not f_date or f_date > as_of_date:
            continue
        if not include_provisional and bool(row.get("is_provisional")):
            continue
        rows.append(row)
    rows.sort(key=lambda r: (str(r.get("frame_date") or ""), str(r.get("ticker") or "")))
    return rows


def summarize_freshness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    source_counts: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()
    lags: list[float] = []
    as_of_diffs: list[float] = []
    provisional_rows = 0

    by_date: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "rows": 0,
            "live": 0,
            "archive_seed": 0,
            "missing": 0,
            "stale": 0,
            "provisional": 0,
            "max_lag_bdays": None,
        }
    )

    for row in rows:
        f_date = str(row.get("frame_date") or "").strip()
        src = str(row.get("source_space") or "unknown")
        source_counts[src] += 1

        is_prov = bool(row.get("is_provisional"))
        if is_prov:
            provisional_rows += 1

        flags = [str(f) for f in (row.get("flags") or [])]
        for flg in flags:
            flag_counts[flg] += 1

        lag_val = row.get("lag_bdays")
        lag_num: float | None = None
        if _is_finite_number(lag_val):
            lag_num = float(lag_val)
            lags.append(lag_num)

        d_frame = _parse_iso_date(f_date)
        d_as_of = _parse_iso_date(row.get("as_of"))
        if d_frame is not None and d_as_of is not None:
            as_of_diffs.append(float((d_frame - d_as_of).days))

        bucket = by_date[f_date]
        bucket["rows"] += 1
        if src == "live":
            bucket["live"] += 1
        elif src == "archive_seed":
            bucket["archive_seed"] += 1
        elif src == "missing":
            bucket["missing"] += 1
        if "STALE" in flags:
            bucket["stale"] += 1
        if is_prov:
            bucket["provisional"] += 1
        if lag_num is not None:
            cur_max = bucket["max_lag_bdays"]
            bucket["max_lag_bdays"] = lag_num if cur_max is None else max(cur_max, lag_num)

    dates = sorted(by_date.keys())
    live_count = source_counts["live"]
    missing_count = source_counts["missing"]
    stale_count = flag_counts["STALE"]

    return {
        "total_rows": total,
        "date_count": len(dates),
        "date_range": {"min": dates[0] if dates else None, "max": dates[-1] if dates else None},
        "source_space_counts": dict(source_counts),
        "live_ratio": round(live_count / total, 4) if total else None,
        "missing_rate": round(missing_count / total, 4) if total else None,
        "stale_rate": round(stale_count / total, 4) if total else None,
        "provisional_rate": round(provisional_rows / total, 4) if total else None,
        "flag_counts": dict(flag_counts),
        "lag_bdays": {
            "count": len(lags),
            "p50": _percentile(lags, 0.5),
            "p95": _percentile(lags, 0.95),
            "max": max(lags) if lags else None,
        },
        "frame_minus_as_of_days": {
            "count": len(as_of_diffs),
            "p50": _percentile(as_of_diffs, 0.5),
            "max": max(as_of_diffs) if as_of_diffs else None,
        },
        "by_date": [{"frame_date": d, **by_date[d]} for d in dates],
    }


def _filter_eval_rows(rows: list[dict[str, Any]], policy: EvalPolicy) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for row in rows:
        source_space = str(row.get("source_space") or "")
        if policy.live_only and source_space != "live":
            continue
        flags = {str(f) for f in (row.get("flags") or [])}
        if "MISSING" in flags or source_space == "missing":
            continue
        filtered.append(row)
    return filtered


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

    raw_rows = _load_all_rows_up_to(history_file, policy.as_of_date, policy.include_provisional)
    freshness = summarize_freshness(raw_rows)

    rows = _filter_eval_rows(raw_rows, policy)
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
        "schema_version": "1.1.0",
        "benchmark_ticker": benchmark,
        "policy": {
            "as_of_date": policy.as_of_date,
            "lookback_days": policy.lookback_days,
            "live_only": policy.live_only,
            "include_provisional": policy.include_provisional,
        },
        "freshness_summary": freshness,
        "window_dates": dates,
        "benchmark_summary": {
            "sample_count": len(bench_ret_by_date),
            "ret_1d_mean": _mean(list(bench_ret_by_date.values())),
            "lag_mean": _mean(bench_lags),
            "stale_count": bench_stale_count,
        },
        "tiles": tile_reports,
    }


def render_markdown(report: dict[str, Any], *, summary_only: bool = False) -> str:
    fs = report["freshness_summary"]
    rng = fs["date_range"]
    lag = fs["lag_bdays"]
    diff = fs["frame_minus_as_of_days"]
    lines = [
        "# SPDR Evaluation & Freshness Summary",
        f"- as_of: {report['policy']['as_of_date']} | live_only: {report['policy']['live_only']}",
        f"- Rows: {fs['total_rows']} across {fs['date_count']} dates ({rng['min']} .. {rng['max']})",
        f"- source_space: {fs['source_space_counts']}",
        f"- live_ratio: {fs['live_ratio']} | missing_rate: {fs['missing_rate']} | stale_rate: {fs['stale_rate']} | provisional_rate: {fs['provisional_rate']}",
        f"- lag_bdays: p50={lag['p50']}, p95={lag['p95']}, max={lag['max']} (n={lag['count']})",
        f"- frame_date - as_of (days): p50={diff['p50']}, max={diff['max']} (n={diff['count']})",
    ]
    if not summary_only:
        bm = report["benchmark_summary"]
        lines.extend([
            "",
            f"- benchmark ({report['benchmark_ticker']}): samples={bm['sample_count']}, ret_1d_mean={bm['ret_1d_mean']}, lag_mean={bm['lag_mean']}",
            f"- evaluated tiles: {len(report['tiles'])} (nonzero={sum(1 for t in report['tiles'] if t['sample_count'] > 0)})",
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate US SPDR 4-lane metrics and freshness summary")
    parser.add_argument("--config", type=Path, default=Path("config/pair_mapping_v1.json"))
    parser.add_argument("--history-file", type=Path, default=Path("data/history/spdr/observations.jsonl"))
    parser.add_argument("--as-of", required=True, help="Boundary frame_date (YYYY-MM-DD)")
    parser.add_argument("--lookback-days", type=int, default=60)
    parser.add_argument("--live-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-provisional", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--format", choices=("json", "markdown"), default="json")
    parser.add_argument("--summary-only", action=argparse.BooleanOptionalAction, default=False)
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
    if args.summary_only:
        payload: Any = report["freshness_summary"]
        rendered = (
            render_markdown(report, summary_only=True)
            if args.format == "markdown"
            else json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        )
    else:
        rendered = (
            render_markdown(report, summary_only=False)
            if args.format == "markdown"
            else json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
