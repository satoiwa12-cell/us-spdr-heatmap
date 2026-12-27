from __future__ import annotations

from typing import Any

EXPECTED_TILE_COUNT = 22
STALE_LAG_BDAYS_THRESHOLD = 1
DEGRADE_LAG_BDAYS_THRESHOLD = 2
HORIZONS = ("1D", "3D", "5D", "20D")


def extract_config_items(config: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("items", "pairs", "mappings", "tiles"):
        val = config.get(key)
        if isinstance(val, list):
            return val
    raise ValueError("config/pair_mapping_v1.json must contain a list under items/pairs/mappings/tiles")


def evaluate_freshness(lag_bdays: int | None, is_missing: bool) -> dict[str, Any]:
    if is_missing or lag_bdays is None:
        return {
            "flags": ["MISSING"],
            "forecast_status": "UNAVAILABLE",
        }
    flags = ["STALE"] if lag_bdays >= STALE_LAG_BDAYS_THRESHOLD else []
    forecast_status = "UNAVAILABLE" if lag_bdays >= DEGRADE_LAG_BDAYS_THRESHOLD else "READY"
    return {
        "flags": flags,
        "forecast_status": forecast_status,
    }


def validate_config_and_dataset(
    config: dict[str, Any],
    dataset: dict[str, Any],
    *,
    forbidden_domestic_path_exists: bool = False,
) -> list[str]:
    errors: list[str] = []

    if forbidden_domestic_path_exists:
        errors.append("Forbidden domestic dataset found in US-SPDR repository")

    items = extract_config_items(config)
    if len(items) != EXPECTED_TILE_COUNT:
        errors.append(f"Config item count mismatch: expected={EXPECTED_TILE_COUNT}, actual={len(items)}")

    frames = dataset.get("frames")
    if not isinstance(frames, list) or not frames:
        errors.append("spdr_dataset_v1.json has no frames")
        return errors

    latest = frames[-1]
    benchmark = latest.get("benchmark")
    if not isinstance(benchmark, dict):
        errors.append("Latest frame benchmark is not a dict")
    else:
        bm_horizons = benchmark.get("horizons")
        bm_flags = benchmark.get("flags") or []
        bm_missing = isinstance(bm_flags, list) and "MISSING" in bm_flags
        if not isinstance(bm_horizons, dict):
            errors.append("Missing horizons dict for benchmark")
        else:
            for h in HORIZONS:
                if h not in bm_horizons:
                    errors.append(f"Missing horizon {h} for benchmark")
                elif bm_missing:
                    h_val = bm_horizons.get(h) or {}
                    if any(h_val.get(k) is not None for k in ("ret", "rs", "vol_ratio")):
                        errors.append(f"MISSING benchmark must have null metrics at {h}")

    tiles = latest.get("tiles")
    if not isinstance(tiles, list):
        errors.append("Latest frame tiles is not a list")
        return errors

    if len(tiles) != EXPECTED_TILE_COUNT:
        errors.append(f"Tile count mismatch: config={len(items)}, latest_frame={len(tiles)}")

    cfg_by_jp = {str(x.get("jp", "")): x for x in items if x.get("jp")}
    data_by_jp = {str(x.get("jp", "")): x for x in tiles if x.get("jp")}

    if set(cfg_by_jp.keys()) != set(data_by_jp.keys()):
        missing_in_data = sorted(set(cfg_by_jp.keys()) - set(data_by_jp.keys()))
        extra_in_data = sorted(set(data_by_jp.keys()) - set(cfg_by_jp.keys()))
        errors.append(f"JP ticker set mismatch: missing={missing_in_data}, extra={extra_in_data}")

    for jp, cfg_item in cfg_by_jp.items():
        tile = data_by_jp.get(jp)
        if not tile:
            continue
        if cfg_item.get("us") != tile.get("us"):
            errors.append(f"US mapping drift for {jp}: cfg={cfg_item.get('us')} data={tile.get('us')}")
        if cfg_item.get("band") != tile.get("band"):
            errors.append(f"Band drift for {jp}: cfg={cfg_item.get('band')} data={tile.get('band')}")

        horizons = tile.get("horizons")
        if not isinstance(horizons, dict):
            errors.append(f"Missing horizons dict for {jp}")
        else:
            for h in HORIZONS:
                if h not in horizons:
                    errors.append(f"Missing horizon {h} for {jp}")

        flags = tile.get("flags")
        lag = tile.get("lag_bdays")
        is_missing = isinstance(flags, list) and "MISSING" in flags
        if is_missing:
            h_map = horizons if isinstance(horizons, dict) else {}
            for h in HORIZONS:
                h_val = h_map.get(h) or {}
                if any(h_val.get(k) is not None for k in ("ret", "rs", "vol_ratio")):
                    errors.append(f"MISSING tile {jp} must have null metrics at {h}")
        if isinstance(lag, int) and lag >= STALE_LAG_BDAYS_THRESHOLD:
            if not (isinstance(flags, list) and "STALE" in flags):
                errors.append(f"Tile {jp} has lag_bdays={lag} without STALE flag")

        corr_source = tile.get("corr_source")
        corr_spy = tile.get("corr_spy")
        if corr_source == "rolling_20d" and not isinstance(corr_spy, (int, float)):
            errors.append(f"Tile {jp} has corr_source=rolling_20d without numeric corr_spy")

    return errors


if __name__ == "__main__":
    import json
    from pathlib import Path

    cfg = json.loads(Path("config/pair_mapping_v1.json").read_text(encoding="utf-8"))
    ds = json.loads(Path("data/spdr_dataset_v1.json").read_text(encoding="utf-8"))
    forbidden = Path("data/heatmap_dataset_v1.json").exists()
    errs = validate_config_and_dataset(cfg, ds, forbidden_domestic_path_exists=forbidden)
    if errs:
        raise SystemExit("Contract validation failed:\n- " + "\n- ".join(errs))
    print("OK: pair_mapping_v1.json and spdr_dataset_v1.json contract verified.")
