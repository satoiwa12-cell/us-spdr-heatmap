from __future__ import annotations

import csv
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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


def _fetch_fred_latest_obs(
    series_id: str,
    timeout_sec: float = 20.0,
    lookback_days: int = 180,
    retries: int = 1,
) -> tuple[float | None, str | None]:
    """FRED公式CSV (fredgraph.csv) から直近期間の有効数値と観測日を返す。失敗時は (None, None)。"""
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start_date}"
    req = urllib.request.Request(url, headers={"User-Agent": "us-spdr-heatmap/1.0"})

    text: str | None = None
    status: int | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = getattr(resp, "status", None)
                text = resp.read().decode("utf-8", errors="replace")
            break
        except urllib.error.HTTPError as exc:
            print(f"[fred] {series_id}: HTTP {exc.code} ({exc.reason})")
            return None, None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < retries:
                time.sleep(1.5)
                continue
            print(f"[fred] {series_id}: fetch error: {exc}")
            return None, None

    if not text:
        return None, None

    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if not header or len(header) < 2:
        print(f"[fred] {series_id}: invalid CSV header (status={status}, header={header})")
        return None, None

    latest_val: float | None = None
    latest_date: str | None = None
    valid_rows = 0
    for row in reader:
        if len(row) < 2:
            continue
        obs_date, raw_val = row[0].strip(), row[1].strip()
        if not raw_val or raw_val == ".":
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            latest_val = val
            latest_date = obs_date
            valid_rows += 1

    print(f"[fred] {series_id}: status={status}, rows={valid_rows}, latest={latest_val} ({latest_date})")
    return latest_val, latest_date


def _derive_regime_label(
    ust_10y: float | None,
    vix: float | None,
    hy_spread_bps: float | None,
) -> str:
    """非加算の文脈ラベル算出。1つでも欠損があれば UNKNOWN に固定。"""
    if ust_10y is None or vix is None or hy_spread_bps is None:
        return "UNKNOWN"
    if vix >= 25.0 or hy_spread_bps >= 500.0:
        return "RISK_OFF"
    if vix < 18.0 and hy_spread_bps < 350.0:
        return "RISK_ON"
    return "NEUTRAL"


def fetch_fred_context_live(
    seed_dataset: dict[str, Any] | None,
    *,
    enable_network: bool | None = None,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    """FRED実取得を優先し、欠損項目のみシードで補完する（非加算・0埋め禁止）。"""
    base = fetch_fred_context_from_seed(seed_dataset)
    if enable_network is None:
        env_flag = os.environ.get("ENABLE_FRED_FETCH", "1").strip().lower()
        enable_network = env_flag not in {"0", "false", "no", "off"}

    if not enable_network:
        print("[fred] network fetch disabled via ENABLE_FRED_FETCH; using seed")
        return base

    ust_val, ust_date = _fetch_fred_latest_obs("DGS10", timeout_sec=timeout_sec)
    vix_val, vix_date = _fetch_fred_latest_obs("VIXCLS", timeout_sec=timeout_sec)
    hy_pct, hy_date = _fetch_fred_latest_obs("BAMLH0A0HYM2", timeout_sec=timeout_sec)
    hy_bps = round(hy_pct * 100.0, 2) if hy_pct is not None else None

    ust_10y = ust_val if ust_val is not None else base.get("ust_10y")
    vix = vix_val if vix_val is not None else base.get("vix")
    hy_spread_bps = hy_bps if hy_bps is not None else base.get("hy_spread_bps")

    dates = [d for d in (ust_date, vix_date, hy_date, base.get("as_of")) if isinstance(d, str) and d]
    as_of = max(dates) if dates else None

    regime_label = _derive_regime_label(
        ust_10y if isinstance(ust_10y, (int, float)) else None,
        vix if isinstance(vix, (int, float)) else None,
        hy_spread_bps if isinstance(hy_spread_bps, (int, float)) else None,
    )

    print(
        f"[fred] summary: as_of={as_of}, ust_10y={ust_10y}, vix={vix}, "
        f"hy_spread_bps={hy_spread_bps}, regime={regime_label}"
    )
    return {
        "as_of": as_of,
        "ust_10y": ust_10y,
        "vix": vix,
        "hy_spread_bps": hy_spread_bps,
        "regime_label": regime_label,
    }
