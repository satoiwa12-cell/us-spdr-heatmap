from __future__ import annotations

import argparse
import json
import math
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
    evaluate_freshness,
    extract_config_items,
    validate_config_and_dataset,
)


def _merge_flags(base_flags: list[str], extra_flags: list[str]) -> list[str]:
    ordered: list[str] = []
    for f in [*base_flags, *extra_flags]:
        if f and f not in ordered:
            ordered.append(f)
    return ordered


def _safe_sign(raw_sign: Any, default: float = 1.0) -> float:
    if raw_sign is None or isinstance(raw_sign, bool):
        return default
    try:
        val = float(raw_sign)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _compute_frame_provisional(
    missing: bool,
    latest_is_ffilled: bool,
    lag_bdays: int | None,
) -> bool:
    if missing or latest_is_ffilled:
        return True
    if isinstance(lag_bdays, int) and lag_bdays > 0:
        return True
    return False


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
    seed_calendar_as_of = (
        str((seed or {}).get("calendar_as_of") or "").strip()
        or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    )
    resolved_archive_dir = archive_dir or (REPO_ROOT / "data" / "archive" / "spdr")

    series_map = fetch_us_spdr_series_live(
        items,
        seed,
        benchmark=benchmark,
        calendar_as_of=seed_calendar_as_of,
        archive_dir=resolved_archive_dir,
    )
    bench_series = series_map.get(benchmark)
    if bench_series is None:
        raise KeyError(f"Benchmark series missing from fetch result: {benchmark}")

    calendar_as_of = bench_series.as_of or seed_calendar_as_of
    frame_date = calendar_as_of

    bench_vol = None if bench_series.missing else compute_vol_ratio(bench_series.volumes)
    bench_horizons = build_horizons_payload(
        bench_series.closes,
        bench_series.closes,
        bench_vol,
        is_missing=bench_series.missing,
        sign=1.0,
    )
    bench_freshness = evaluate_freshness(bench_series.lag_bdays, bench_series.missing)
    bench_extra_flags: list[str] = []
    if bench_series.missing and "MISSING" not in bench_freshness["flags"]:
        bench_extra_flags.append("MISSING")
    if bench_series.latest_is_ffilled:
        bench_extra_flags.append("STALE")
    bench_flags = _merge_flags(list(bench_freshness["flags"]), bench_extra_flags)

    seed_tiles_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    if seed and isinstance(seed.get("frames"), list) and seed["frames"]:
        latest_seed_frame = seed["frames"][-1]
        for t in latest_seed_frame.get("tiles") or []:
            jp = str(t.get("jp") or "").strip()
            us = str(t.get("us") or "").strip()
            if jp and us:
                seed_tiles_by_key[(jp, us)] = t

    tiles_out: list[dict[str, Any]] = []
    for item in items:
        jp = str(item.get("jp") or "").strip()
        us = str(item.get("us") or "").strip()
        if not jp or not us:
            raise ValueError(f"Invalid config item missing jp/us: {item}")

        ts = series_map.get(us)
        if ts is None:
            raise KeyError(f"Tile series missing from fetch result: {us}")

        seed_tile = seed_tiles_by_key.get((jp, us), {})
        raw_sign = item.get("sign", seed_tile.get("sign", 1.0))
        sign = _safe_sign(raw_sign, default=1.0)

        freshness = evaluate_freshness(ts.lag_bdays, ts.missing)
        extra_flags: list[str] = []
        if ts.missing and "MISSING" not in freshness["flags"]:
            extra_flags.append("MISSING")
        if ts.latest_is_ffilled:
            extra_flags.append("STALE")
        tile_flags = _merge_flags(list(freshness["flags"]), extra_flags)

        vol_ratio = None if ts.missing else compute_vol_ratio(ts.volumes)
        horizons_payload = build_horizons_payload(
            ts.closes,
            bench_series.closes,
            vol_ratio,
            is_missing=ts.missing,
            sign=sign,
        )

        corr_spy: float | None = None
        corr_source = "missing"
        if not ts.missing:
            if ts.ret_space == "raw_price":
                corr_spy = compute_rolling_corr(ts.closes, bench_series.closes, window=20)
            if corr_spy is not None:
                corr_source = "rolling_20d"
            elif ts.corr_spy_hint is not None:
                corr_spy = ts.corr_spy_hint
                corr_source = "hint_seed"
            elif isinstance(seed_tile.get("corr_spy"), (int, float)):
                corr_spy = float(seed_tile["corr_spy"])
                corr_source = "hint_seed"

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
                "as_of": ts.as_of,
                "lag_bdays": ts.lag_bdays,
                "flags": tile_flags,
                "corr_spy": corr_spy,
                "corr_source": corr_source,
                "horizons": horizons_payload,
            }
        )

    frame_is_provisional = _compute_frame_provisional(
        bench_series.missing,
        bench_series.latest_is_ffilled,
        bench_series.lag_bdays,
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
            "rs_definition": "aligned_directional_spread",
            "fred_scoring": "excluded_context_only",
        },
        "fred_context": fetch_fred_context_live(seed),
        "frames": [
            {
                "date": frame_date,
                "is_provisional": frame_is_provisional,
                "benchmark": {
                    "ticker": benchmark,
                    "as_of": bench_series.as_of,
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
```[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span)[span_4](start_span)[span_4](end_span)[span_5](start_span)[span_5](end_span)[span_6](start_span)[span_6](end_span)

---

## 2. `.github/workflows/spdr_dataset.yml`（全文）

```yaml
name: Build and Validate US SPDR Dataset

on:
  schedule:
    # US引け後（JST 07:30頃を想定したUTC指定。サマータイム差は手動実行または調整で吸収）
    - cron: "30 22 * * 1-5"
  workflow_dispatch:
    inputs:
      archive_snapshot:
        description: "Save daily snapshot under data/archive/spdr/YYYY-MM-DD.json"
        required: false
        default: "true"
        type: choice
        options:
          - "true"
          - "false"
      enable_yf_fetch:
        description: "Enable Yahoo Finance live fetch"
        required: false
        default: "true"
        type: choice
        options:
          - "true"
          - "false"
      dry_run:
        description: "Run build and validation without committing changes"
        required: false
        default: "false"
        type: choice
        options:
          - "false"
          - "true"

permissions:
  contents: write

concurrency:
  group: spdr-dataset-pipeline
  cancel-in-progress: false

jobs:
  build-and-validate:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    env:
      TZ: America/New_York
      ENABLE_YF_FETCH: "1"
      ENABLE_TWELVEDATA_FALLBACK: "0"

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install dependencies (if present)
        run: |
          python -m pip install --upgrade pip
          if [ -f requirements.txt ]; then
            pip install -r requirements.txt
          fi

      - name: Restore market cache
        uses: actions/cache@v4
        with:
          path: data/cache
          key: spdr-market-cache-v1-${{ runner.os }}-${{ github.run_id }}
          restore-keys: |
            spdr-market-cache-v1-${{ runner.os }}-

      - name: Verify pre-build config and dataset contract
        run: |
          test -f config/pair_mapping_v1.json
          test -f data/spdr_dataset_v1.json
          test ! -f data/heatmap_dataset_v1.json
          test -f scripts/build_spdr_dataset.py
          PYTHONPATH=. python -m scripts.validators

      - name: Run SPDR dataset builder
        env:
          FRED_API_KEY: ${{ secrets.FRED_API_KEY }}
          ENABLE_YF_FETCH: ${{ inputs.enable_yf_fetch || 'true' }}
          DRY_RUN: ${{ inputs.dry_run || 'false' }}
        run: |
          cp data/spdr_dataset_v1.json /tmp/spdr_seed.json
          if [ "$DRY_RUN" = "true" ]; then
            python scripts/build_spdr_dataset.py \
              --config config/pair_mapping_v1.json \
              --seed-dataset /tmp/spdr_seed.json \
              --output data/spdr_dataset_v1.json \
              --dry-run
          else
            python scripts/build_spdr_dataset.py \
              --config config/pair_mapping_v1.json \
              --seed-dataset /tmp/spdr_seed.json \
              --output data/spdr_dataset_v1.json
          fi

      - name: Verify post-build dataset contract
        env:
          DRY_RUN: ${{ inputs.dry_run || 'false' }}
        run: |
          if [ "$DRY_RUN" != "true" ]; then
            PYTHONPATH=. python -m scripts.validators
          fi

      - name: Archive snapshot
        env:
          ARCHIVE_SNAPSHOT: ${{ inputs.archive_snapshot || 'true' }}
          DRY_RUN: ${{ inputs.dry_run || 'false' }}
        run: |
          if [ "$ARCHIVE_SNAPSHOT" = "true" ] && [ "$DRY_RUN" != "true" ]; then
            python scripts/archive_snapshot.py \
              --input data/spdr_dataset_v1.json \
              --archive-dir data/archive/spdr \
              --keep-days 90 \
              --prune-old
          else
            echo "Skipping archive snapshot (ARCHIVE_SNAPSHOT=$ARCHIVE_SNAPSHOT, DRY_RUN=$DRY_RUN)"
          fi

      - name: Run unit tests (if present)
        run: |
          if [ -d tests ]; then
            if ! python -m pytest --version >/dev/null 2>&1; then
              python -m pip install -q pytest
            fi
            PYTHONPATH=. python -m pytest -q
          else
            echo "tests/ missing; skipping unit tests."
          fi

      - name: Commit and push updated dataset
        env:
          DRY_RUN: ${{ inputs.dry_run || 'false' }}
        run: |
          if [ "$DRY_RUN" = "true" ]; then
            echo "Dry-run enabled; skipping commit and push."
            exit 0
          fi
          git config user.name "github-actions[bot]"
          git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
          git add data/spdr_dataset_v1.json
          if [ -d data/archive/spdr ]; then
            git add data/archive/spdr
          fi
          if git diff --cached --quiet; then
            echo "No changes to commit."
            exit 0
          fi
          git commit -m "chore(spdr): update spdr_dataset_v1.json and archive index"
          git pull --rebase --autostash origin main
          git push
```[span_7](start_span)[span_7](end_span)[span_8](start_span)[span_8](end_span)[span_9](start_span)[span_9](end_span)
