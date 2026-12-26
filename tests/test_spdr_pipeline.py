from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_spdr_dataset import build_dataset
from scripts.calculators import build_horizons_payload, compute_rolling_corr, compute_vol_ratio
from scripts.fetchers import collect_unique_tickers
from scripts.validators import evaluate_freshness, validate_config_and_dataset


def _sample_config(count: int = 22) -> dict:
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
    assert evaluate_freshness(0, True) == {"flags": ["MISSING"], "forecast_status": "UNAVAILABLE"}


def test_horizons_missing_and_inverse_sign() -> None:
    closes = [100.0, 102.0, 104.0]
    bench = [100.0, 101.0, 102.0]
    vol_ratio = compute_vol_ratio([100.0] * 20 + [150.0])
    assert vol_ratio == 1.5

    inv = build_horizons_payload(closes, bench, vol_ratio, is_missing=False, sign=-1.0)
    assert inv["1D"]["ret"] == -0.019608

    missing = build_horizons_payload([], bench, None, is_missing=True, sign=1.0)
    assert missing["1D"] == {"ret": None, "rs": None, "vol_ratio": None, "signal": "UNAVAILABLE"}


def test_rolling_corr_insufficient_history_returns_none() -> None:
    assert compute_rolling_corr([100.0, 101.0], [100.0, 101.0], window=20) is None


def test_build_dataset_from_repo_files_if_present(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "config" / "pair_mapping_v1.json"
    data_path = REPO_ROOT / "data" / "spdr_dataset_v1.json"
    if not (cfg_path.exists() and data_path.exists()):
        cfg = _sample_config(22)
        cfg_path = tmp_path / "pair_mapping_v1.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        out_path = tmp_path / "spdr_dataset_v1.json"
        ds = build_dataset(cfg_path, out_path, dry_run=False)
        assert len(ds["frames"][-1]["tiles"]) == 22
        return

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ds = json.loads(data_path.read_text(encoding="utf-8"))
    forbidden = (REPO_ROOT / "data" / "heatmap_dataset_v1.json").exists()
    errors = validate_config_and_dataset(cfg, ds, forbidden_domestic_path_exists=forbidden)
    assert errors == []

def test_short_closes_keeps_longer_horizons_none() -> None:
    closes = [100.0, 100.4]
    bench = [100.0, 100.4]
    payload = build_horizons_payload(closes, bench, 1.05, is_missing=False, sign=1.0)
    assert payload["1D"]["ret"] == 0.004
    assert payload["3D"]["ret"] is None
    assert payload["5D"]["ret"] is None
    assert payload["20D"]["ret"] is None


def test_seed_inverse_roundtrip_behavior_documented() -> None:
    # fetch_us_spdr_series_from_seed は 1D.ret から closes を復元し、
    # build_horizons_payload 側で sign=-1.0 を再適用する契約を確認する
    closes = [100.0, 100.4]
    bench = [100.0, 100.4]
    payload = build_horizons_payload(closes, bench, 1.03, is_missing=False, sign=-1.0)
    assert payload["1D"]["ret"] == -0.004

def test_seed_inverse_rebuild_is_idempotent(tmp_path: Path) -> None:
    config_path = tmp_path / "pair_mapping_v1.json"
    seed_path = tmp_path / "spdr_dataset_v1.json"
    out_path = tmp_path / "out.json"

    config = {
        "benchmark_ticker": "SPY",
        "timezone": "America/New_York",
        "items": [
            {
                "jp": "1357.T",
                "us": "SH",
                "name": "NEXT FUNDS 日経平均ダブルインバース/インバース枠",
                "mapping_type": "INVERSE",
                "sign": -1.0,
            }
        ],
    }
    seed = {
        "schema_version": "1.0.0",
        "calendar_as_of": "2026-12-25",
        "timezone": "America/New_York",
        "benchmark_ticker": "SPY",
        "frames": [
            {
                "date": "2026-12-25",
                "is_provisional": False,
                "benchmark": {
                    "ticker": "SPY",
                    "as_of": "2026-12-25",
                    "lag_bdays": 0,
                    "flags": [],
                    "corr_spy": 1.0,
                    "horizons": {"1D": {"ret": 0.004, "rs": 0.0, "vol_ratio": 1.0}},
                },
                "tiles": [
                    {
                        "jp": "1357.T",
                        "us": "SH",
                        "mapping_type": "INVERSE",
                        "sign": -1.0,
                        "as_of": "2026-12-25",
                        "lag_bdays": 0,
                        "flags": [],
                        "horizons": {
                            "1D": {"ret": -0.004, "rs": -0.008, "vol_ratio": 1.0},
                            "3D": {"ret": None, "rs": None, "vol_ratio": None},
                            "5D": {"ret": None, "rs": None, "vol_ratio": None},
                            "20D": {"ret": None, "rs": None, "vol_ratio": None},
                        },
                    }
                ],
            }
        ],
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    seed_path.write_text(json.dumps(seed, ensure_ascii=False), encoding="utf-8")

    first = build_dataset(config_path, out_path, seed_path=seed_path, dry_run=True)
    second = build_dataset(config_path, out_path, seed_path=seed_path, dry_run=True)

    first_ret = first["frames"][0]["tiles"][0]["horizons"]["1D"]["ret"]
    second_ret = second["frames"][0]["tiles"][0]["horizons"]["1D"]["ret"]
    assert first_ret == -0.004
    assert second_ret == -0.004
    assert first["frames"][0]["tiles"][0]["horizons"]["3D"]["ret"] is None


def test_missing_tile_does_not_get_zero_filled_from_seed(tmp_path: Path) -> None:
    config_path = tmp_path / "pair_mapping_v1.json"
    seed_path = tmp_path / "spdr_dataset_v1.json"
    out_path = tmp_path / "out.json"

    config = {
        "benchmark_ticker": "SPY",
        "timezone": "America/New_York",
        "items": [{"jp": "1615.T", "us": "XLV", "mapping_type": "DIRECT", "sign": 1.0}],
    }
    seed = {
        "schema_version": "1.0.0",
        "calendar_as_of": "2026-12-25",
        "timezone": "America/New_York",
        "benchmark_ticker": "SPY",
        "frames": [
            {
                "date": "2026-12-25",
                "is_provisional": False,
                "benchmark": {
                    "ticker": "SPY",
                    "as_of": "2026-12-25",
                    "lag_bdays": 0,
                    "flags": [],
                    "corr_spy": 1.0,
                    "horizons": {"1D": {"ret": 0.002, "rs": 0.0, "vol_ratio": 1.0}},
                },
                "tiles": [],
            }
        ],
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    seed_path.write_text(json.dumps(seed, ensure_ascii=False), encoding="utf-8")

    built = build_dataset(config_path, out_path, seed_path=seed_path, dry_run=True)
    tile = built["frames"][0]["tiles"][0]
    assert "MISSING" in tile["flags"]
    assert tile["horizons"]["1D"]["ret"] is None


