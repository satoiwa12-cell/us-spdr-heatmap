from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.archive_snapshot import rebuild_index
from scripts.build_spdr_dataset import build_dataset
from scripts.calculators import (
    build_horizons_payload,
    compute_period_return,
    compute_rolling_corr,
    compute_vol_ratio,
)
from scripts.fetchers import TickerSeries, collect_unique_tickers, fetch_us_spdr_series_live
from scripts.series_aligner import align_series_to_calendar
from scripts.validators import evaluate_freshness, validate_config_and_dataset


def _sample_config(count: int = 22) -> dict[str, Any]:
    base_items = [
        ("topOuter", "1623.T", "鉄鋼非鉄", "XME", "PROXY", 1.0, 1.5),
        ("topOuter", "1620.T", "素材化学", "XLB", "DIRECT", 1.0, 1.5),
        ("topOuter", "1619.T", "建設資材", "XHB", "PROXY", 1.0, 1.5),
        ("topOuter", "1618.T", "エネルギー", "XLE", "DIRECT", 1.0, 1.5),
        ("topInner", "1625.T", "電機精密", "XLK", "DIRECT", 1.0, 1.2),
        ("topInner", "1629.T", "商社卸売", "JPN", "PROXY", 1.0, 1.2),
        ("topInner", "1624.T", "機械", "XLI", "DIRECT", 1.0, 1.5),
        ("topInner", "1622.T", "自動車", "CARZ", "PROXY", 1.0, 1.5),
        ("bottomInner", "1615.T", "銀行", "KBE", "PROXY", 1.0, 1.2),
        ("bottomInner", "1632.T", "金融除銀", "XLF", "DIRECT", 1.0, 1.2),
        ("bottomInner", "1626.T", "情報通信", "XLC", "DIRECT", 1.0, 1.2),
        ("bottomInner", "1617.T", "食品", "XLP", "DIRECT", 1.0, 1.2),
        ("bottomInner", "1621.T", "医薬品", "XLV", "DIRECT", 1.0, 1.2),
        ("bottomInner", "1630.T", "小売", "XRT", "PROXY", 1.0, 1.5),
        ("bottomInner", "1628.T", "運輸物流", "XLI", "DIRECT", 1.0, 1.5),
        ("bottomInner", "1633.T", "不動産", "XLRE", "DIRECT", 1.0, 1.5),
        ("bottomOuter", "1627.T", "電力ガス", "XLU", "DIRECT", 1.0, 1.5),
        ("bottomOuter", "1489.T", "高配当50", "XLF", "PROXY", 1.0, 1.2),
        ("bottomOuter", "200A.T", "日経半導", "SMH", "PROXY", 1.0, 1.2),
        ("bottomOuter", "1540.T", "純金信託", "GLD", "DIRECT", 1.0, 1.2),
        ("bottomOuter", "1357.T", "日経Wインバース", "SH", "INVERSE", -1.0, 1.2),
        ("bottomOuter", "1321.T", "N225参考", "SPY", "BENCHMARK", 1.0, 1.2),
    ][:count]
    return {
        "schema_version": "1.0.0",
        "benchmark_ticker": "SPY",
        "timezone": "America/New_York",
        "items": [
            {
                "band": band,
                "jp": jp,
                "name": name,
                "us": us,
                "mapping_type": mtype,
                "sign": sign,
                "weight": 1.0,
                "th": th,
            }
            for band, jp, name, us, mtype, sign, th in base_items
        ],
    }


def test_unique_tickers_deduplicates_shared_etfs() -> None:
    cfg = _sample_config(22)
    tickers = collect_unique_tickers(cfg["items"], benchmark="SPY")
    assert tickers[0] == "SPY"
    assert tickers.count("XLI") == 1
    assert tickers.count("XLF") == 1
    assert "XLC" in tickers


def test_freshness_degradation_rules() -> None:
    assert evaluate_freshness(0, False) == {"flags": [], "forecast_status": "READY"}
    assert evaluate_freshness(1, False) == {"flags": ["STALE"], "forecast_status": "READY"}
    assert evaluate_freshness(2, False) == {"flags": ["STALE"], "forecast_status": "UNAVAILABLE"}
    assert evaluate_freshness(None, False) == {"flags": ["MISSING"], "forecast_status": "UNAVAILABLE"}
    assert evaluate_freshness(0, True) == {"flags": ["MISSING"], "forecast_status": "UNAVAILABLE"}


def test_horizons_aligned_directional_rs_and_missing() -> None:
    closes = [100.0, 102.0, 104.0]
    bench = [100.0, 101.0, 102.0]
    vol_ratio = compute_vol_ratio([100.0] * 20 + [150.0])
    assert vol_ratio == pytest.approx(1.5, abs=1e-6)

    inv = build_horizons_payload(closes, bench, vol_ratio, is_missing=False, sign=-1.0)
    raw_ret_1d = compute_period_return(closes, 1)
    bench_ret_1d = compute_period_return(bench, 1)
    assert raw_ret_1d is not None and bench_ret_1d is not None

    # sign=-1.0 の単発反転契約と、同一方向基準（raw_ret - bench_ret）の RS を検証
    assert inv["1D"]["ret"] == pytest.approx(round(raw_ret_1d * -1.0, 6), abs=1e-6)
    assert inv["1D"]["rs"] == pytest.approx(round(raw_ret_1d - bench_ret_1d, 6), abs=1e-6)

    missing = build_horizons_payload([], bench, None, is_missing=True, sign=1.0)
    assert missing["1D"] == {"ret": None, "rs": None, "vol_ratio": None, "signal": "UNAVAILABLE"}


def test_rolling_corr_insufficient_history_and_partial_pairs() -> None:
    assert compute_rolling_corr([100.0, 101.0], [100.0, 101.0], window=20) is None
    series_a = [100.0 + i for i in range(22)]
    series_b = [200.0 + i * 2 for i in range(22)]
    series_a[5] = None
    corr = compute_rolling_corr(series_a, series_b, window=20, min_pairs=15)
    assert corr is not None


def test_align_series_to_calendar_tracks_effective_as_of_and_ffill() -> None:
    cal = ["2026-12-21", "2026-12-22", "2026-12-23"]
    aligned = align_series_to_calendar(
        cal,
        ["2026-12-21", "2026-12-22"],
        [100.0, 101.0],
        [1000.0, 1100.0],
        max_ffill_days=1,
    )
    assert aligned.closes == [100.0, 101.0, 101.0]
    assert aligned.effective_as_of == "2026-12-22"
    assert aligned.latest_is_ffilled is True
    assert aligned.ffill_steps_used == 1


def test_validators_rejects_rolling_20d_without_numeric_corr() -> None:
    cfg_path = REPO_ROOT / "config" / "pair_mapping_v1.json"
    data_path = REPO_ROOT / "data" / "spdr_dataset_v1.json"
    if not (cfg_path.exists() and data_path.exists()):
        return

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ds = json.loads(data_path.read_text(encoding="utf-8"))
    ds["frames"][-1]["tiles"][0]["corr_source"] = "rolling_20d"
    ds["frames"][-1]["tiles"][0]["corr_spy"] = None
    errors = validate_config_and_dataset(cfg, ds, forbidden_domestic_path_exists=False)
    assert any("corr_source=rolling_20d" in e for e in errors)


def test_archive_rebuild_index_prunes_expired_snapshots(tmp_path: Path) -> None:
    for i in range(5):
        day = f"2026-01-0{i + 1}"
        snap = {"frames": [{"date": day, "is_provisional": False}]}
        (tmp_path / f"{day}.json").write_text(json.dumps(snap), encoding="utf-8")

    idx = rebuild_index(tmp_path, keep_days=3, prune_old=True)
    assert idx["dates"] == ["2026-01-03", "2026-01-04", "2026-01-05"]
    assert not (tmp_path / "2026-01-01.json").exists()
    assert not (tmp_path / "2026-01-02.json").exists()
    assert (tmp_path / "2026-01-03.json").exists()


def test_fetch_live_offline_returns_missing_without_seed_numeric_fill(tmp_path: Path) -> None:
    cfg = _sample_config(22)
    series_map = fetch_us_spdr_series_live(
        cfg["items"],
        None,
        benchmark="SPY",
        calendar_as_of="2026-12-25",
        archive_dir=tmp_path / "empty_archive",
        enable_yf=False,
        enable_twelvedata_fallback=False,
    )
    assert isinstance(series_map["SPY"], TickerSeries)
    assert series_map["SPY"].missing is True
    assert series_map["SPY"].lag_bdays is None
    assert series_map["SH"].missing is True
    assert series_map["SH"].ret_space == "missing"


def test_build_dataset_from_repo_files_if_present(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "config" / "pair_mapping_v1.json"
    data_path = REPO_ROOT / "data" / "spdr_dataset_v1.json"
    if not (cfg_path.exists() and data_path.exists()):
        cfg = _sample_config(22)
        cfg_path = tmp_path / "pair_mapping_v1.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        out_path = tmp_path / "spdr_dataset_v1.json"
        ds = build_dataset(cfg_path, out_path, dry_run=True)
        assert len(ds["frames"][-1]["tiles"]) == 22
        return

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ds = json.loads(data_path.read_text(encoding="utf-8"))
    forbidden = (REPO_ROOT / "data" / "heatmap_dataset_v1.json").exists()
    errors = validate_config_and_dataset(cfg, ds, forbidden_domestic_path_exists=forbidden)
    assert errors == []
