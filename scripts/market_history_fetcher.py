from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo


@dataclass
class MarketHistory:
    ticker: str
    dates: list[str]
    closes: list[float | None]
    volumes: list[float | None]
    as_of: str | None
    source: str
    is_provisional: bool = False


def _parse_zone(tz_name: str | None) -> ZoneInfo:
    if not tz_name:
        return ZoneInfo("America/New_York")
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return ZoneInfo("America/New_York")


def _http_get_json(
    url: str,
    *,
    headers: dict[str, str],
    timeout_sec: float = 15.0,
    retries: int = 2,
    label: str = "http",
) -> dict[str, Any] | None:
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
            return None
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (2**attempt))
                continue
            print(f"[{label}] HTTP {exc.code} ({exc.reason})")
            return None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < retries:
                time.sleep(1.5 * (2**attempt))
                continue
            print(f"[{label}] fetch error: {exc}")
            return None
    return None


def fetch_yahoo_chart_history(
    ticker: str,
    *,
    range_str: str = "6mo",
    timeout_sec: float = 15.0,
    retries: int = 2,
) -> MarketHistory | None:
    """Yahoo Finance v8 chart API から日次 OHLCV 履歴を取得する。"""
    encoded = urllib.parse.quote(ticker, safe="")
    query = urllib.parse.urlencode(
        {"range": range_str, "interval": "1d", "includePrePost": "false"}
    )
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?{query}"
    payload = _http_get_json(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; us-spdr-heatmap/1.0)",
            "Accept": "application/json",
        },
        timeout_sec=timeout_sec,
        retries=retries,
        label=f"yf:{ticker}",
    )
    if not payload:
        return None

    result = (((payload.get("chart") or {}).get("result")) or [None])[0]
    if not isinstance(result, dict):
        return None

    timestamps = result.get("timestamp") or []
    quote = (((result.get("indicators") or {}).get("quote")) or [{}])[0] or {}
    closes_raw = quote.get("close") or []
    volumes_raw = quote.get("volume") or []
    tz = _parse_zone(str(((result.get("meta") or {}).get("timezone")) or "America/New_York"))

    dates: list[str] = []
    closes: list[float | None] = []
    volumes: list[float | None] = []

    for ts, c, v in zip(timestamps, closes_raw, volumes_raw):
        if not isinstance(ts, (int, float)):
            continue
        if not (isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(float(c))):
            continue
        dt_str = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(tz).strftime("%Y-%m-%d")
        v_val = (
            float(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            else None
        )
        dates.append(dt_str)
        closes.append(round(float(c), 6))
        volumes.append(v_val)

    if not dates:
        return None

    return MarketHistory(
        ticker=ticker,
        dates=dates,
        closes=closes,
        volumes=volumes,
        as_of=dates[-1],
        source="live_yf",
        is_provisional=False,
    )


def fetch_twelvedata_history(
    ticker: str,
    *,
    api_key: str,
    outputsize: int = 120,
    timeout_sec: float = 15.0,
) -> MarketHistory | None:
    """予備API（Twelve Data）による日次履歴取得。明示有効時のみ使用。"""
    query = urllib.parse.urlencode(
        {
            "symbol": ticker,
            "interval": "1day",
            "outputsize": str(outputsize),
            "apikey": api_key,
        }
    )
    url = f"https://api.twelvedata.com/time_series?{query}"
    payload = _http_get_json(
        url,
        headers={"User-Agent": "us-spdr-heatmap/1.0"},
        timeout_sec=timeout_sec,
        retries=1,
        label=f"td:{ticker}",
    )
    if not payload or payload.get("status") == "error":
        return None

    values = payload.get("values")
    if not isinstance(values, list) or not values:
        return None

    ordered = list(reversed(values))
    dates: list[str] = []
    closes: list[float | None] = []
    volumes: list[float | None] = []

    for row in ordered:
        if not isinstance(row, dict):
            continue
        dt_str = str(row.get("datetime") or "").strip()[:10]
        raw_close = row.get("close")
        try:
            c_val = float(raw_close)
        except (TypeError, ValueError):
            continue
        if not dt_str or not math.isfinite(c_val):
            continue
        raw_vol = row.get("volume")
        try:
            v_val = float(raw_vol) if raw_vol not in (None, "") else None
            if v_val is not None and not math.isfinite(v_val):
                v_val = None
        except (TypeError, ValueError):
            v_val = None
        dates.append(dt_str)
        closes.append(round(c_val, 6))
        volumes.append(v_val)

    if not dates:
        return None

    return MarketHistory(
        ticker=ticker,
        dates=dates,
        closes=closes,
        volumes=volumes,
        as_of=dates[-1],
        source="live_twelvedata",
        is_provisional=False,
    )


def fetch_market_history_with_fallback(
    ticker: str,
    *,
    range_str: str = "6mo",
    enable_yahoo: bool = True,
    enable_twelvedata_fallback: bool = False,
    twelvedata_api_key: str | None = None,
) -> MarketHistory | None:
    if enable_yahoo:
        hist = fetch_yahoo_chart_history(ticker, range_str=range_str)
        if hist is not None:
            return hist

    if enable_twelvedata_fallback:
        key = (
            twelvedata_api_key
            if twelvedata_api_key is not None
            else os.environ.get("TWELVE_DATA_API_KEY", "")
        ).strip()
        if key:
            return fetch_twelvedata_history(ticker, api_key=key)

    return None

