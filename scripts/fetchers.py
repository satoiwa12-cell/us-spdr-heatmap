from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from scripts.market_history_fetcher import fetch_market_history_with_fallback


@dataclass
class TickerSeries:
    ticker: str
    as_of: str | None
    lag_bdays: int | None
    closes: list[float | None]
    volumes: list[float | None]
    dates: list[str] | None = None
    source: str = "seed"
    is_provisional: bool = False
    missing: bool = False
    corr_spy_hint: float | None = None
    corr_source: str = "seed"
    seed_ret_is_signed: bool = False


def count_business_days(start_iso: str | None, end_iso: str | None) -> int | None:
    """start_iso から end_iso までの土日除外営業日数を返す。"""
    if not start_iso or not end_iso:
        return None
    try:
        d0 = date.fromisoformat(start_iso[:10])
        d1 = date.fromisoformat(end_iso[:10])
    except ValueError:
        return None
    if d1 <= d0:
        return 0
    cur = d0
    bdays = 0
    while cur < d1:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            bdays += 1
    return bdays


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


def load_archive_series_fallback(
    archive_dir: Path,
    benchmark: str = "SPY",
    max_files: int = 30,
) -> dict[str, dict[str, Any]]:
    """data/archive/spdr/*.json からティッカー別の直近系列を復元する。"""
    if not archive_dir.exists() or not archive_dir.is_dir():
        return {}

    files = sorted(
        [p for p in archive_dir.glob("*.json") if p.name != "index.json"],
        key=lambda p: p.name,
    )[-max_files:]

    series_by_ticker: dict[str, list[tuple[str, float | None, float | None]]] = {}
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        frames = payload.get("frames") if isinstance(payload, dict) else None
        if not isinstance(frames, list) or not frames:
            continue
        frame = frames[-1]
        frame_date = str(frame.get("date") or path.stem)

        bm = frame.get("benchmark") or {}
        if str(bm.get("ticker") or benchmark) == benchmark:
            bh = (bm.get("horizons") or {}).get("1D") or {}
            ret_1d = bh.get("ret")
            vol = bh.get("vol_ratio")
            if isinstance(ret_1d, (int, float)) and math.isfinite(float(ret_1d)):
                series_by_ticker.setdefault(benchmark, []).append(
                    (
                        str(bm.get("as_of") or frame_date),
                        round(100.0 * (1.0 + float(ret_1d)), 6),
                        float(vol) if isinstance(vol, (int, float)) else 1.0,
                    )
                )

        for tile in frame.get("tiles") or []:
            us = str(tile.get("us") or "").strip()
            if not us:
                continue
            flags = tile.get("flags") or []
            if "MISSING" in flags:
                continue
            h1d = (tile.get("horizons") or {}).get("1D") or {}
            ret_1d = h1d.get("ret")
            vol = h1d.get("vol_ratio")
            if isinstance(ret_1d, (int, float)) and math.isfinite(float(ret_1d)):
                series_by_ticker.setdefault(us, []).append(
                    (
                        str(tile.get("as_of") or frame_date),
                        round(100.0 * (1.0 + float(ret_1d)), 6),
                        float(vol) if isinstance(vol, (int, float)) else 1.0,
                    )
                )

    out: dict[str, dict[str, Any]] = {}
    for ticker, rows in series_by_ticker.items():
        rows.sort(key=lambda x: x[0])
        dedup: dict[str, tuple[float | None, float | None]] = {}
        for dt, c, v in rows:
            dedup[dt] = (c, v)
        dates = sorted(dedup.keys())
        out[ticker] = {
            "dates": dates,
            "closes": [dedup[d][0] for d in dates],
            "volumes": [dedup[d][1] for d in dates],
            "as_of": dates[-1] if dates else None,
        }
    return out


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
            as_of = seed_bench.get("as_of") or seed_date or calendar_as_of
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=as_of,
                lag_bdays=lag if isinstance(lag, int) else None,
                closes=closes,
                volumes=volumes,
                dates=[as_of] * len(closes) if as_of and closes else None,
                source="seed_benchmark",
                is_provisional=False,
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
                dates=None,
                source="missing",
                is_provisional=False,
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
        as_of = tile.get("as_of") or seed_date or calendar_as_of
        series_map[ticker] = TickerSeries(
            ticker=ticker,
            as_of=as_of,
            lag_bdays=lag if isinstance(lag, int) else None,
            closes=closes,
            volumes=volumes,
            dates=[as_of] * len(closes) if as_of and closes else None,
            source="seed",
            is_provisional=False,
            missing=missing,
            corr_spy_hint=float(corr_hint) if isinstance(corr_hint, (int, float)) else None,
            corr_source=str(tile.get("corr_source") or "seed"),
            seed_ret_is_signed=not missing,
        )

    return series_map


def fetch_us_spdr_series_live(
    items: list[dict[str, Any]],
    seed_dataset: dict[str, Any] | None,
    *,
    benchmark: str = "SPY",
    calendar_as_of: str | None = None,
    archive_dir: Path | None = None,
    range_str: str = "6mo",
    enable_network: bool | None = None,
    enable_twelvedata_fallback: bool | None = None,
) -> dict[str, TickerSeries]:
    """ティッカー一意化で実系列を取得し、失敗時はアーカイブ→シードへ縮退する。"""
    tickers = collect_unique_tickers(items, benchmark=benchmark)
    seed_map = fetch_us_spdr_series_from_seed(
        items, seed_dataset, benchmark=benchmark, calendar_as_of=calendar_as_of
    )

    if enable_network is None:
        env_flag = os.environ.get("ENABLE_YF_FETCH", "1").strip().lower()
        enable_network = env_flag not in {"0", "false", "no", "off"}

    if enable_twelvedata_fallback is None:
        td_flag = os.environ.get("ENABLE_TWELVEDATA_FALLBACK", "0").strip().lower()
        enable_twelvedata_fallback = td_flag in {"1", "true", "yes", "on"}

    archive_map = (
        load_archive_series_fallback(archive_dir, benchmark=benchmark)
        if archive_dir is not None
        else {}
    )

    series_map: dict[str, TickerSeries] = {}
    ref_date = calendar_as_of

    for idx, ticker in enumerate(tickers):
        hist = (
            fetch_market_history_with_fallback(
                ticker,
                range_str=range_str,
                enable_yahoo=enable_network,
                enable_twelvedata_fallback=enable_twelvedata_fallback,
            )
            if enable_network
            else None
        )

        if hist is not None and hist.closes:
            if ticker == benchmark and hist.as_of:
                ref_date = hist.as_of
            as_of = hist.as_of or ref_date
            lag = count_business_days(as_of, ref_date) if (as_of and ref_date) else None
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=as_of,
                lag_bdays=lag,
                closes=hist.closes,
                volumes=hist.volumes,
                dates=hist.dates,
                source=hist.source,
                is_provisional=hist.is_provisional,
                missing=False,
                corr_spy_hint=seed_map[ticker].corr_spy_hint,
                corr_source=hist.source,
                seed_ret_is_signed=False,
            )
            if idx < len(tickers) - 1:
                time.sleep(0.25)
            continue

        arc = archive_map.get(ticker)
        if arc and arc.get("closes"):
            as_of = arc.get("as_of") or ref_date
            lag = count_business_days(as_of, ref_date) if (as_of and ref_date) else None
            series_map[ticker] = TickerSeries(
                ticker=ticker,
                as_of=as_of,
                lag_bdays=lag,
                closes=arc["closes"],
                volumes=arc["volumes"],
                dates=arc.get("dates"),
                source="archive",
                is_provisional=False,
                missing=False,
                corr_spy_hint=seed_map[ticker].corr_spy_hint,
                corr_source="archive",
                seed_ret_is_signed=False,
            )
            continue

        series_map[ticker] = seed_map[ticker]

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


def _fetch_fred_latest_obs_api(
    series_id: str,
    api_key: str,
    *,
    timeout_sec: float = 15.0,
    retries: int = 1,
    limit: int = 10,
) -> tuple[float | None, str | None]:
    query = urllib.parse.urlencode(
        {
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": str(limit),
        }
    )
    url = f"https://api.stlouisfed.org/fred/series/observations?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "us-spdr-heatmap/1.0"})

    payload: dict[str, Any] | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
            break
        except urllib.error.HTTPError as exc:
            print(f"[fred] {series_id}: HTTP {exc.code} ({exc.reason})")
            return None, None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < retries:
                time.sleep(1.0)
                continue
            print(f"[fred] {series_id}: fetch error: {exc}")
            return None, None

    if not payload:
        return None, None

    observations = payload.get("observations")
    if not isinstance(observations, list):
        print(f"[fred] {series_id}: missing observations list")
        return None, None

    for obs in observations:
        if not isinstance(obs, dict):
            continue
        obs_date = str(obs.get("date") or "").strip()
        raw_val = str(obs.get("value") or "").strip()
        if not obs_date or not raw_val or raw_val == ".":
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(val):
            print(f"[fred] {series_id}: latest={val} ({obs_date})")
            return val, obs_date

    print(f"[fred] {series_id}: no valid observations in response")
    return None, None


def _derive_regime_label(
    ust_10y: float | None,
    vix: float | None,
    hy_spread_bps: float | None,
) -> str:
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
    api_key: str | None = None,
    enable_network: bool | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any]:
    base = fetch_fred_context_from_seed(seed_dataset)
    if enable_network is None:
        env_flag = os.environ.get("ENABLE_FRED_FETCH", "1").strip().lower()
        enable_network = env_flag not in {"0", "false", "no", "off"}

    resolved_key = (api_key if api_key is not None else os.environ.get("FRED_API_KEY", "")).strip()
    if not enable_network:
        print("[fred] network fetch disabled via ENABLE_FRED_FETCH; using seed")
        return base
    if not resolved_key:
        print("[fred] FRED_API_KEY not set; using seed/fallback")
        return base

    ust_val, ust_date = _fetch_fred_latest_obs_api("DGS10", resolved_key, timeout_sec=timeout_sec)
    vix_val, vix_date = _fetch_fred_latest_obs_api("VIXCLS", resolved_key, timeout_sec=timeout_sec)
    hy_pct, hy_date = _fetch_fred_latest_obs_api("BAMLH0A0HYM2", resolved_key, timeout_sec=timeout_sec)
    hy_bps = round(hy_pct * 100.0, 2) if hy_pct is not None else None

    ust_10y = ust_val if ust_val is not None else base.get("ust_10y")
    vix = vix_val if vix_val is not None else base.get("vix")
    hy_spread_bps = hy_bps if hy_bps is not None else base.get("hy_spread_bps")

    live_dates = [d for d in (ust_date, vix_date, hy_date) if isinstance(d, str) and d]
    if live_dates:
        as_of = max(live_dates)
    elif ust_10y is not None and vix is not None and hy_spread_bps is not None:
        as_of = base.get("as_of") if isinstance(base.get("as_of"), str) else None
    else:
        as_of = None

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
