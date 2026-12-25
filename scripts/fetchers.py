from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TickerSeries:
    ticker: str
    as_of: str | None
    lag_bdays: int | None
    closes: list[float | None]
    volumes: list[float | None]
    missing: bool = False
    corr_spy_hint: float | None = None
    corr_source: str = "seed"


def collect_unique_tickers(items: list[dict[str, Any]], benchmark: str = "SPY") -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    for ticker in [benchmark, *(str(x.get("us", "")).strip() for x in items)]:
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        ordered.append(ticker)
    return ordered


def load_seed_dataset(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_us_spdr_series_from_seed(
    items: list[dict[str, Any]],
    seed_dataset: dict[str, Any] | None,
    *,
    benchmark: str = "SPY",
    calendar_as_of: str | None = None,
) -> dict[str, TickerSeries]:
    tickers = collect_unique_tickers(items, benchmark=benchmark)
    series_map: dict[str, TickerSeries] = {}

    seed_bench: dict[str, Any] = {}
    seed_tiles_by_us: dict[str, dict[str, Any]] = {}
    seed_date: str | None = None

    if seed_dataset and isinstance(seed_dataset.get("frames"), list) and seed_dataset["frames"]:
        latest = seed_dataset["frames"][-1]
        seed_date = latest.get("date")
        seed_bench = latest.get("benchmark") or {}
        for tile in latest.get("tiles") or []:
            us = tile.get("us")
            if us and us not in seed_tiles_by_us:
                seed_tiles_by_us[us] = tile

    for ticker in tickers:
        if ticker == benchmark and seed_bench:
            h1d = (seed_bench.get("horizons") or {}).get("1D") or {}
            ret_1d = h1d.get("ret")
            closes = [100.0, round(100.0 * (1.0 + float(ret_1d)), 6)] if isinstance(ret_1d, (int, float)) else []
            vol = h1d.get("vol_ratio")
            volumes = [1.0, float(vol)] if isinstance(vol, (int, float)) else []
            flags = seed_bench.get("flags") or []
            lag = seed_bench.get("lag_bdays")
            missing = "MISSING" in flags or not closes
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=seed_bench.get("as_of") or seed_date or calendar_as_of,
                lag_bdays=lag if isinstance(lag, int) else None,
                closes=closes,
                volumes=volumes,
                missing=missing,
                corr_spy_hint=1.0,
                corr_source="seed_benchmark",
            )
            continue

        tile = seed_tiles_by_us.get(ticker)
        if not tile:
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=seed_date or calendar_as_of,
                lag_bdays=None,
                closes=[],
                volumes=[],
                missing=True,
                corr_spy_hint=None,
                corr_source="missing",
            )
            continue

        flags = tile.get("flags") or []
        lag = tile.get("lag_bdays")
        h1d = (tile.get("horizons") or {}).get("1D") or {}
        ret_1d = h1d.get("ret")
        vol = h1d.get("vol_ratio")
        missing = "MISSING" in flags or not isinstance(ret_1d, (int, float))

        closes = [] if missing else [100.0, round(100.0 * (1.0 + float(ret_1d)), 6)]
        volumes = [] if missing else [1.0, float(vol) if isinstance(vol, (int, float)) else 1.0]
        corr_hint = tile.get("corr_spy")
        series_map[ticker] = TickerSeries(
            ticker=ticker,
            as_of=tile.get("as_of") or seed_date or calendar_as_of,
            lag_bdays=lag if isinstance(lag, int) else None,
            closes=closes,
            volumes=volumes,
            missing=missing,
            corr_spy_hint=float(corr_hint) if isinstance(corr_hint, (int, float)) else None,
            corr_source=str(tile.get("corr_source") or "seed"),
        )

    return series_map


def fetch_fred_context_from_seed(seed_dataset: dict[str, Any] | None) -> dict[str, Any]:
    default_ctx = {
        "as_of": None,
        "ust_10y": None,
        "vix": None,
        "hy_spread_bps": None,
        "regime_label": "UNKNOWN",
    }
    if not seed_dataset or not isinstance(seed_dataset.get("fred_context"), dict):
        return default_ctx
    merged = dict(default_ctx)
    merged.update(seed_dataset["fred_context"])
    return merged
