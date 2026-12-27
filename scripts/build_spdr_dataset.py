from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.calculators import build_horizons_payload, compute_rolling_corr, compute_vol_ratio
from scripts.fetchers import (
    fetch_fred_context_live,
    fetch_us_spdr_series_live,
    load_seed_dataset,
)
from scripts.validators import (
    HORIZONS,
    evaluate_freshness,
    extract_config_items,
    validate_config_and_dataset,
)


def build_dataset(
    config_path: Path,
    output_path: Path,
    *,
    seed_path: Path | None = None,
    archive_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    items = extract_config_items(config)

    effective_seed_path = seed_path or output_path
    seed = load_seed_dataset(effective_seed_path)

    benchmark = str(config.get("benchmark_ticker") or (seed or {}).get("benchmark_ticker") or "SPY")
    timezone_name = str(config.get("timezone") or (seed or {}).get("timezone") or "America/New_York")
    calendar_as_of = (
        str((seed or {}).get("calendar_as_of") or "")
        or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    )

    effective_archive_dir = archive_dir if archive_dir is not None else (REPO_ROOT / "data" / "archive" / "spdr")

    series_map = fetch_us_spdr_series_live(
        items,
        seed,
        benchmark=benchmark,
        calendar_as_of=calendar_as_of,
        archive_dir=effective_archive_dir,
    )
    bench_series = series_map[benchmark]
    bench_vol = compute_vol_ratio(bench_series.volumes) if not bench_series.missing else None
    bench_horizons = build_horizons_payload(
        bench_series.closes,
        bench_series.closes,
        bench_vol,
        is_missing=bench_series.missing,
        sign=1.0,
    )
    bench_freshness = evaluate_freshness(bench_series.lag_bdays, bench_series.missing)
    bench_flags = list(bench_freshness["flags"])

    seed_tiles_by_jp: dict[str, dict[str, Any]] = {}
    frame_date = calendar_as_of
    is_provisional = bool(bench_series.is_provisional)
    if seed and isinstance(seed.get("frames"), list) and seed["frames"]:
        latest_seed_frame = seed["frames"][-1]
        frame_date = str(latest_seed_frame.get("date") or calendar_as_of)
        is_provisional = bool(latest_seed_frame.get("is_provisional", False)) or bool(bench_series.is_provisional)
        for t in latest_seed_frame.get("tiles") or []:
            if t.get("jp"):
                seed_tiles_by_jp[str(t["jp"])] = t

    if not bench_series.missing and bench_series.as_of:
        frame_date = bench_series.as_of
        calendar_as_of = bench_series.as_of

    tiles_out: list[dict[str, Any]] = []
    for item in items:
        jp = str(item["jp"])
        us = str(item["us"])
        sign = float(item.get("sign", 1.0))
        seed_tile = seed_tiles_by_jp.get(jp, {})
        ts = series_map[us]

        freshness = evaluate_freshness(ts.lag_bdays, ts.missing)
        tile_flags = list(freshness["flags"])
        if ts.missing and "MISSING" not in tile_flags:
            tile_flags.append("MISSING")

        vol_ratio = None if ts.missing else compute_vol_ratio(ts.volumes)
        if vol_ratio is None and not ts.missing and isinstance(seed_tile.get("horizons"), dict):
            seed_vol = (seed_tile["horizons"].get("1D") or {}).get("vol_ratio")
            if isinstance(seed_vol, (int, float)):
                vol_ratio = float(seed_vol)

        effective_build_sign = 1.0 if ts.seed_ret_is_signed else sign
        horizons_payload = build_horizons_payload(
            ts.closes,
            bench_series.closes,
            vol_ratio,
            is_missing=ts.missing,
            sign=effective_build_sign,
        )

        # 実系列が短く 3D/5D/20D が None の場合のみシードから補完（MISSING時は厳格に None 維持）
        if not ts.missing and isinstance(seed_tile.get("horizons"), dict):
            for h in HORIZONS:
                seed_h = seed_tile["horizons"].get(h) or {}
                if horizons_payload[h]["ret"] is None and isinstance(seed_h.get("ret"), (int, float)):
                    horizons_payload[h]["ret"] = seed_h.get("ret")
                if horizons_payload[h]["rs"] is None and isinstance(seed_h.get("rs"), (int, float)):
                    horizons_payload[h]["rs"] = seed_h.get("rs")
                if horizons_payload[h]["vol_ratio"] is None and isinstance(seed_h.get("vol_ratio"), (int, float)):
                    horizons_payload[h]["vol_ratio"] = seed_h.get("vol_ratio")
                if isinstance(seed_h.get("signal"), str) and horizons_payload[h]["signal"] == "NONE":
                    horizons_payload[h]["signal"] = seed_h.get("signal")

        corr_spy = None if ts.missing else compute_rolling_corr(ts.closes, bench_series.closes, window=20)
        if corr_spy is None and not ts.missing:
            corr_spy = ts.corr_spy_hint

        tiles_out.append(
            {
                "band": item.get("band") or seed_tile.get("band"),
                "jp": jp,
                "name": item.get("name") or seed_tile.get("name") or jp,
                "us": us,
                "mapping_type": item.get("mapping_type") or seed_tile.get("mapping_type") or "DIRECT",
                "sign": sign,
                "weight": item.get("weight", seed_tile.get("weight", 1.0)),
                "th": item.get("th", seed_tile.get("th", 1.2)),
                "as_of": ts.as_of or frame_date,
                "lag_bdays": ts.lag_bdays,
                "flags": tile_flags,
                "corr_spy": corr_spy,
                "corr_source": "rolling_20d" if (not ts.missing and len(ts.closes) >= 21) else ts.corr_source,
                "horizons": horizons_payload,
            }
        )

    dataset: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "calendar_as_of": calendar_as_of,
        "timezone": timezone_name,
        "benchmark_ticker": benchmark,
        "contracts": {
            "lag_rule": "US[t] -> JP[t+1]",
            "vol_ratio": "daily_reference",
            "corr_definition": "corr_spy",
            "fred_scoring": "excluded_context_only",
        },
        "fred_context": fetch_fred_context_live(seed),
        "frames": [
            {
                "date": frame_date,
                "is_provisional": is_provisional,
                "benchmark": {
                    "ticker": benchmark,
                    "as_of": bench_series.as_of or frame_date,
                    "lag_bdays": bench_series.lag_bdays,
                    "flags": bench_flags,
                    "corr_spy": 1.0,
                    "horizons": bench_horizons,
                },
                "tiles": tiles_out,
            }
        ],
    }

    forbidden_domestic = (REPO_ROOT / "data" / "heatmap_dataset_v1.json").exists()
    errors = validate_config_and_dataset(
        config,
        dataset,
        forbidden_domestic_path_exists=forbidden_domestic,
    )
    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))

    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and validate US SPDR dataset v1")
    parser.add_argument("--config", type=Path, default=Path("config/pair_mapping_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("data/spdr_dataset_v1.json"))
    parser.add_argument("--seed-dataset", type=Path, default=None)
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    build_dataset(
        args.config,
        args.output,
        seed_path=args.seed_dataset,
        archive_dir=args.archive_dir,
        dry_run=args.dry_run,
    )
    print(f"OK: built and validated {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
