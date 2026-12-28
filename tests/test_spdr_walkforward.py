from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_spdr_walkforward import (
    WalkforwardPolicy,
    evaluate_spdr_walkforward,
    render_markdown,
)
from scripts.market_history_fetcher import MarketHistory


def _sample_config() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "benchmark_ticker": "SPY",
        "timezone": "America/New_York",
        "items": [
            {"band": "topInner", "jp": "1629.T", "name": "商社卸売", "us": "JPN", "sign": 1.0},
            {"band": "topInner", "jp": "1624.T", "name": "機械", "us": "XLI", "sign": 1.0},
            {"band": "bottomInner", "jp": "1628.T", "name": "運輸物流", "us": "XLI", "sign": 1.0},
            {"band": "bottomInner", "jp": "1632.T", "name": "金融除銀", "us": "XLF", "sign": 1.0},
            {"band": "bottomOuter", "jp": "1489.T", "name": "高配当50", "us": "XLF", "sign": 1.0},
            {"band": "bottomOuter", "jp": "1357.T", "name": "日経Wインバース", "us": "SH", "sign": -1.0},
        ],
    }


def _synth_history(
    ticker: str,
    n_days: int = 120,
    base: float = 100.0,
    drift: float = 0.001,
    amp: float = 0.01,
    phase: float = 0.0,
) -> MarketHistory:
    dates: list[str] = []
    closes: list[float | None] = []
    volumes: list[float | None] = []

    price = base
    for i in range(n_days):
        # 週末を飛ばした営業日風の日付生成（2026-06-01 起点）
        day_num = i
        year = 2026
        month = 6 + (day_num // 22)
        day = 1 + (day_num % 22)
        if month > 12:
            year += (month - 1) // 12
            month = ((month - 1) % 12) + 1
        dates.append(f"{year:04d}-{month:02d}-{day:02d}")

        if i > 0:
            r = drift + amp * math.sin(i * 0.35 + phase)
            price = max(1.0, price * (1.0 + r))
        closes.append(round(price, 6))
        volumes.append(float(1_000_000 + i * 5_000))

    return MarketHistory(
        ticker=ticker,
        dates=dates,
        closes=closes,
        volumes=volumes,
        as_of=dates[-1],
        source="synth_test",
        is_provisional=False,
    )


def test_walkforward_excludes_jpn_deduplicates_peers_and_is_deterministic() -> None:
    cfg = _sample_config()
    histories: dict[str, MarketHistory | None] = {
        "SPY": _synth_history("SPY", n_days=120, base=500.0, drift=0.0008, amp=0.008, phase=0.0),
        "XLI": _synth_history("XLI", n_days=120, base=120.0, drift=0.0012, amp=0.014, phase=0.7),
        "XLF": _synth_history("XLF", n_days=120, base=40.0, drift=0.0010, amp=0.011, phase=1.4),
        "SH": _synth_history("SH", n_days=120, base=50.0, drift=-0.0007, amp=0.009, phase=0.2),
        "JPN": None,
    }
    policy = WalkforwardPolicy(
        horizons=(1, 3, 5, 20),
        range_str="6mo",
        exclude_tickers=("JPN",),
        enable_yf=False,
        enable_twelvedata_fallback=False,
    )

    rep1 = evaluate_spdr_walkforward(cfg, policy, histories_override=histories)
    rep2 = evaluate_spdr_walkforward(cfg, policy, histories_override=histories)

    assert rep1 == rep2
    assert rep1["excluded_tickers"] == ["JPN"]
    assert set(rep1["lanes"].keys()) == {"1d", "3d", "5d", "20d"}

    lane_1d = rep1["lanes"]["1d"]
    assert lane_1d["active_peers"] == ["SH", "XLI", "XLF"]
    assert lane_1d["active_peer_count"] == 3
    assert lane_1d["folds_count"] > 0

    md = render_markdown(rep1)
    assert "# US SPDR 4-Lane Walk-Forward Report" in md
    assert "| 5d |" in md


def test_walkforward_handles_missing_benchmark_gracefully() -> None:
    cfg = _sample_config()
    histories: dict[str, MarketHistory | None] = {
        "SPY": None,
        "XLI": _synth_history("XLI", n_days=60),
        "XLF": _synth_history("XLF", n_days=60),
        "SH": _synth_history("SH", n_days=60),
    }
    policy = WalkforwardPolicy(
        horizons=(1, 3, 5, 20),
        enable_yf=False,
        enable_twelvedata_fallback=False,
    )

    rep = evaluate_spdr_walkforward(cfg, policy, histories_override=histories)
    assert rep["calendar_rows"] == 0
    assert rep["panel_audit"]["benchmark_missing"] is True
    for key in ("1d", "3d", "5d", "20d"):
        assert rep["lanes"][key]["folds_count"] == 0
        assert rep["lanes"][key]["overall_rmse"] is None


def test_walkforward_inverse_sign_changes_panel_predictions() -> None:
    cfg = _sample_config()
    base_histories: dict[str, MarketHistory | None] = {
        "SPY": _synth_history("SPY", n_days=120, base=500.0, drift=0.001, amp=0.01, phase=0.0),
        "XLI": _synth_history("XLI", n_days=120, base=120.0, drift=0.002, amp=0.015, phase=0.5),
        "XLF": _synth_history("XLF", n_days=120, base=40.0, drift=0.0015, amp=0.012, phase=1.2),
        "SH": _synth_history("SH", n_days=120, base=50.0, drift=-0.001, amp=0.01, phase=0.1),
    }
    policy = WalkforwardPolicy(horizons=(5,), enable_yf=False)
    rep_inv = evaluate_spdr_walkforward(cfg, policy, histories_override=base_histories)

    cfg_pos = _sample_config()
    for item in cfg_pos["items"]:
        if item["us"] == "SH":
            item["sign"] = 1.0
    rep_pos = evaluate_spdr_walkforward(cfg_pos, policy, histories_override=base_histories)

    assert rep_inv["lanes"]["5d"]["folds"] != rep_pos["lanes"]["5d"]["folds"]
