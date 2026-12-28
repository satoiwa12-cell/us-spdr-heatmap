from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.market_history_fetcher import MarketHistory, fetch_market_history_with_fallback
from scripts.series_aligner import align_series_to_calendar
from scripts.validators import extract_config_items

HORIZONS: tuple[int, ...] = (1, 3, 5, 20)
DEFAULT_ALPHAS: tuple[float, ...] = (50.0, 100.0, 250.0, 500.0)
HORIZON_DEFAULTS: dict[int, tuple[int, int]] = {
    1: (45, 10),
    3: (35, 8),
    5: (40, 10),
    20: (30, 5),
}
STATUS_PRIORITY: dict[str, int] = {
    "PRIMARY_OBSERVE": 3,
    "SECONDARY": 2,
    "HOLD_RECHECK": 1,
    "INSUFFICIENT_DATA": 0,
}


@dataclass(frozen=True)
class WalkforwardPolicy:
    horizons: tuple[int, ...] = HORIZONS
    range_str: str = "6mo"
    max_ffill_days: int = 1
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    exclude_tickers: tuple[str, ...] = ("JPN",)
    enable_yf: bool = True
    enable_twelvedata_fallback: bool = False
    allow_ffilled_latest_in_eval: bool = False
    min_folds_for_status: int = 5
    primary_corr_threshold: float = 0.10
    primary_hit_rate_threshold: float = 0.48


@dataclass
class FoldMetrics:
    fold: int
    train_end: str
    test_range: list[str]
    alpha: float
    train_samples: int
    test_samples: int
    rmse: float
    hit_rate: float
    hit_rate_abs_ref: float
    corr: float
    pred_mean: float
    y_mean: float


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _normalize_sign(raw_sign: Any, default: float = 1.0) -> float:
    if not _is_finite_number(raw_sign):
        return -1.0 if default < 0 else 1.0
    return -1.0 if float(raw_sign) < 0 else 1.0


def classify_lane_status(
    lane: dict[str, Any],
    policy: WalkforwardPolicy = WalkforwardPolicy(),
) -> tuple[str, str]:
    folds_count = int(lane.get("folds_count") or 0)
    corr = lane.get("overall_corr")
    hit_rate = lane.get("overall_hit_rate")

    if folds_count < policy.min_folds_for_status or not _is_finite_number(corr) or not _is_finite_number(hit_rate):
        return "INSUFFICIENT_DATA", f"folds={folds_count} (<{policy.min_folds_for_status}) or missing metrics"

    corr_f = float(corr)
    hit_f = float(hit_rate)

    if corr_f >= policy.primary_corr_threshold and hit_f >= policy.primary_hit_rate_threshold:
        return (
            "PRIMARY_OBSERVE",
            f"corr={corr_f:.4f}>={policy.primary_corr_threshold:.2f}, hit={hit_f:.4f}>={policy.primary_hit_rate_threshold:.2f}",
        )
    if corr_f >= 0.0:
        return "SECONDARY", f"corr={corr_f:.4f}>=0.0, hit={hit_f:.4f}"
    return "HOLD_RECHECK", f"corr={corr_f:.4f}<0.0, hit={hit_f:.4f}"


def _build_lane_status_summary(
    lanes: dict[str, Any],
    policy: WalkforwardPolicy,
) -> dict[str, Any]:
    by_status: dict[str, list[str]] = {
        "PRIMARY_OBSERVE": [],
        "SECONDARY": [],
        "HOLD_RECHECK": [],
        "INSUFFICIENT_DATA": [],
    }
    best_key: str | None = None
    best_rank = (-1, -1e9, -1e9)

    for key in ("1d", "3d", "5d", "20d"):
        lane = lanes.get(key)
        if not isinstance(lane, dict):
            continue
        status = str(lane.get("status") or "INSUFFICIENT_DATA")
        by_status.setdefault(status, []).append(key)

        prio = STATUS_PRIORITY.get(status, 0)
        corr_v = float(lane["overall_corr"]) if _is_finite_number(lane.get("overall_corr")) else -1e9
        hit_v = float(lane["overall_hit_rate"]) if _is_finite_number(lane.get("overall_hit_rate")) else -1e9
        rank = (prio, corr_v, hit_v)
        if rank > best_rank:
            best_rank = rank
            best_key = key

    return {
        "recommended_primary_lane": best_key,
        "by_status": by_status,
    }


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    _, p = X.shape
    gram = X.T @ X + float(alpha) * np.eye(p)
    rhs = X.T @ y
    return np.linalg.solve(gram, rhs)


def _standardize_split(X_train: np.ndarray, X_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.nanmean(X_train, axis=0)
    sd = np.nanstd(X_train, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_train_s = np.clip((X_train - mu) / sd, -5.0, 5.0)
    X_eval_s = np.clip((X_eval - mu) / sd, -5.0, 5.0)
    return X_train_s, X_eval_s


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not math.isfinite(val) else val


def _select_ridge_alpha(X_tr: np.ndarray, y_tr: np.ndarray, alphas: tuple[float, ...]) -> float:
    split = max(20, int(len(y_tr) * 0.8))
    if split >= len(y_tr):
        return float(alphas[len(alphas) // 2])
    X_sub, y_sub = X_tr[:split], y_tr[:split]
    X_val, y_val = X_tr[split:], y_tr[split:]
    X_sub_s, X_val_s = _standardize_split(X_sub, X_val)

    best_alpha = float(alphas[len(alphas) // 2])
    best_score = -1e9
    for alpha in alphas:
        weights = _fit_ridge(X_sub_s, y_sub, alpha)
        pred_val = X_val_s @ weights
        rmse_val = float(np.sqrt(np.mean((y_val - pred_val) ** 2)))
        hit_val = float(np.mean(np.sign(pred_val) == np.sign(y_val)))
        corr_val = _safe_corr(pred_val, y_val)
        score = hit_val + 0.15 * corr_val - 0.25 * rmse_val
        if score > best_score:
            best_score = score
            best_alpha = float(alpha)
    return best_alpha


def _collect_peer_contracts(config: dict[str, Any], benchmark: str, excluded: set[str]) -> dict[str, float]:
    items = extract_config_items(config)
    signs_by_us: dict[str, float] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        us = str(item.get("us") or "").strip()
        if not us or us == benchmark or us in excluded:
            continue
        sign = _normalize_sign(item.get("sign", 1.0), default=1.0)
        if us not in signs_by_us:
            signs_by_us[us] = sign
        elif signs_by_us[us] != sign:
            signs_by_us[us] = 1.0
    return signs_by_us


def _build_aligned_panels(
    histories: dict[str, MarketHistory | None],
    benchmark: str,
    peer_signs: dict[str, float],
    policy: WalkforwardPolicy,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    bench_hist = histories.get(benchmark)
    if bench_hist is None or not bench_hist.dates or not bench_hist.closes:
        empty_df = pd.DataFrame()
        return empty_df, empty_df, {"benchmark_missing": True, "tickers": {}}

    calendar_dates = list(bench_hist.dates)
    close_map: dict[str, list[float | None]] = {}
    vol_map: dict[str, list[float | None]] = {}
    audit_map: dict[str, dict[str, Any]] = {}

    all_tickers = [benchmark, *sorted(peer_signs.keys())]
    for ticker in all_tickers:
        hist = histories.get(ticker)
        if hist is None or not hist.dates or not hist.closes:
            audit_map[ticker] = {
                "status": "MISSING",
                "source": None,
                "as_of": None,
                "ffill_steps_used": 0,
                "latest_is_ffilled": False,
                "missing_days_count": len(calendar_dates),
            }
            continue

        aligned = align_series_to_calendar(
            calendar_dates,
            hist.dates,
            hist.closes,
            hist.volumes,
            max_ffill_days=policy.max_ffill_days,
        )
        if aligned.latest_is_ffilled and not policy.allow_ffilled_latest_in_eval and ticker == benchmark:
            audit_map[ticker] = {
                "status": "FFILLED_BENCHMARK_WARN",
                "source": hist.source,
                "as_of": aligned.effective_as_of,
                "ffill_steps_used": aligned.ffill_steps_used,
                "latest_is_ffilled": aligned.latest_is_ffilled,
                "missing_days_count": aligned.missing_days_count,
            }

        close_map[ticker] = aligned.closes
        vol_map[ticker] = aligned.volumes
        audit_map[ticker] = {
            "status": "OK",
            "source": hist.source,
            "as_of": aligned.effective_as_of,
            "ffill_steps_used": aligned.ffill_steps_used,
            "latest_is_ffilled": aligned.latest_is_ffilled,
            "missing_days_count": aligned.missing_days_count,
        }

    dt_index = pd.to_datetime(calendar_dates)
    close_df = pd.DataFrame(close_map, index=dt_index).sort_index()
    vol_df = pd.DataFrame(vol_map, index=dt_index).sort_index()
    return close_df, vol_df, {"benchmark_missing": False, "tickers": audit_map}


def _build_horizon_panels(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    benchmark: str,
    peer_signs: dict[str, float],
    horizon: int,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    active_peers = [t for t in peer_signs.keys() if t in close_df.columns]
    if benchmark not in close_df.columns or not active_peers:
        return {}, active_peers

    ret_1d = close_df.pct_change(1, fill_method=None)
    ret_h_raw = close_df.pct_change(horizon, fill_method=None)
    ret_20d_raw = close_df.pct_change(20, fill_method=None)

    ret_h = ret_h_raw.copy()
    ret_20d = ret_20d_raw.copy()
    ret_1d_adj = ret_1d.copy()
    for ticker, sign in peer_signs.items():
        if ticker in close_df.columns:
            ret_h[ticker] = ret_h_raw[ticker] * sign
            ret_20d[ticker] = ret_20d_raw[ticker] * sign
            ret_1d_adj[ticker] = ret_1d[ticker] * sign

    log_ret_1d = np.log((1.0 + ret_1d).clip(lower=1e-6))
    vol_20d = log_ret_1d.rolling(20, min_periods=10).std()
    risk_adj_h = ret_h / (vol_20d + 1e-4)

    bm_ret_h = ret_h_raw[benchmark]
    rs_h = ret_h.sub(bm_ret_h, axis=0)

    if not vol_df.empty:
        common_v_cols = [c for c in close_df.columns if c in vol_df.columns]
        v_aligned = vol_df.reindex(index=close_df.index, columns=common_v_cols).astype(float)
        v_ma_h = v_aligned.rolling(horizon, min_periods=max(2, horizon // 2) if horizon >= 4 else 1).mean()
        v_ma_20 = v_aligned.rolling(20, min_periods=10).mean()
        vol_ratio_h = np.log((v_ma_h + 1.0) / (v_ma_20 + 1.0))
    else:
        vol_ratio_h = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)

    fwd_ret_h = ret_h.shift(-horizon)
    fwd_bm_h = bm_ret_h.shift(-horizon)
    target_excess_h = fwd_ret_h.sub(fwd_bm_h, axis=0)
    cs_mean_h = target_excess_h[active_peers].mean(axis=1)
    target_cs_h = target_excess_h.sub(cs_mean_h, axis=0)

    return (
        {
            "ret_1d": ret_1d_adj,
            "ret_h": ret_h,
            "ret_20d": ret_20d,
            "rs_h": rs_h,
            "risk_adj_h": risk_adj_h,
            "vol_ratio_h": vol_ratio_h,
            "fwd_bm_h": fwd_bm_h,
            "target_cs_h": target_cs_h,
            "target_excess_h": target_excess_h,
        },
        active_peers,
    )


def _build_samples(
    panels: dict[str, pd.DataFrame],
    peer_cols: list[str],
    date_slice: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[pd.Timestamp]]:
    if not panels:
        return np.empty((0, 6)), np.empty((0,)), np.empty((0,)), []

    X_rows: list[list[float]] = []
    y_rows: list[float] = []
    y_raw_rows: list[float] = []
    dates_out: list[pd.Timestamp] = []

    fwd_bm = panels["fwd_bm_h"]
    ret_1d = panels["ret_1d"]
    ret_h = panels["ret_h"]
    ret_20d = panels["ret_20d"]
    rs_h = panels["rs_h"]
    risk_adj_h = panels["risk_adj_h"]
    vol_ratio_h = panels["vol_ratio_h"]
    target_cs_h = panels["target_cs_h"]
    target_excess_h = panels["target_excess_h"]

    for dt in date_slice:
        bm_v = fwd_bm.loc[dt] if dt in fwd_bm.index else np.nan
        if not math.isfinite(float(bm_v)) if pd.notna(bm_v) else True:
            continue
        for col in peer_cols:
            vals = [
                ret_1d.loc[dt, col],
                ret_h.loc[dt, col],
                ret_20d.loc[dt, col],
                rs_h.loc[dt, col],
                risk_adj_h.loc[dt, col],
                vol_ratio_h.loc[dt, col] if col in vol_ratio_h.columns else 0.0,
            ]
            yt_cs = target_cs_h.loc[dt, col]
            yt_raw = target_excess_h.loc[dt, col]
            if (
                all(pd.notna(v) and math.isfinite(float(v)) for v in vals)
                and pd.notna(yt_cs)
                and math.isfinite(float(yt_cs))
                and pd.notna(yt_raw)
                and math.isfinite(float(yt_raw))
            ):
                X_rows.append([float(v) for v in vals])
                y_rows.append(float(np.clip(float(yt_cs), -0.5, 0.5)))
                y_raw_rows.append(float(np.clip(float(yt_raw), -0.5, 0.5)))
                dates_out.append(dt)

    if not X_rows:
        return np.empty((0, 6)), np.empty((0,)), np.empty((0,)), []
    return (
        np.asarray(X_rows, dtype=float),
        np.asarray(y_rows, dtype=float),
        np.asarray(y_raw_rows, dtype=float),
        dates_out,
    )


def evaluate_horizon_walkforward(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    benchmark: str,
    peer_signs: dict[str, float],
    horizon: int,
    policy: WalkforwardPolicy,
    *,
    min_train: int | None = None,
    test_step: int | None = None,
) -> dict[str, Any]:
    default_train, default_step = HORIZON_DEFAULTS[horizon]
    eff_min_train = default_train if min_train is None else min_train
    eff_test_step = default_step if test_step is None else test_step

    panels, active_peers = _build_horizon_panels(close_df, vol_df, benchmark, peer_signs, horizon)
    dates = close_df.index
    folds: list[FoldMetrics] = []
    chosen_alphas: list[float] = []
    fold_idx = 0

    if not close_df.empty and active_peers:
        for train_end in range(eff_min_train, len(dates) - horizon, eff_test_step):
            test_start = train_end
            test_end = min(train_end + eff_test_step, len(dates) - horizon)
            train_dates = dates[: max(0, train_end - horizon)]
            test_dates = dates[test_start:test_end]

            X_tr, y_tr, _, _ = _build_samples(panels, active_peers, train_dates)
            X_te, y_te, y_te_raw, d_te = _build_samples(panels, active_peers, test_dates)
            if len(y_tr) < 40 or len(y_te) < 5:
                continue

            best_alpha = _select_ridge_alpha(X_tr, y_tr, policy.alphas)
            X_tr_s, X_te_s = _standardize_split(X_tr, X_te)
            weights = _fit_ridge(X_tr_s, y_tr, best_alpha)
            pred_cs = X_te_s @ weights

            pred_df = pd.DataFrame({"dt": d_te, "pred_cs": pred_cs})
            cs_te_mean = pd.Series(y_te_raw, index=d_te).groupby(level=0).mean()
            pred_abs = pred_cs + pred_df["dt"].map(cs_te_mean).to_numpy(dtype=float)

            err = y_te - pred_cs
            rmse = float(np.sqrt(np.mean(err**2)))
            hit_cs = float(np.mean(np.sign(pred_cs) == np.sign(y_te)))
            hit_abs = float(np.mean(np.sign(pred_abs) == np.sign(y_te_raw)))
            corr = _safe_corr(pred_cs, y_te)

            chosen_alphas.append(best_alpha)
            folds.append(
                FoldMetrics(
                    fold=fold_idx,
                    train_end=str(train_dates[-1].date()),
                    test_range=[str(test_dates[0].date()), str(test_dates[-1].date())],
                    alpha=best_alpha,
                    train_samples=int(len(y_tr)),
                    test_samples=int(len(y_te)),
                    rmse=round(rmse, 6),
                    hit_rate=round(hit_cs, 4),
                    hit_rate_abs_ref=round(hit_abs, 4),
                    corr=round(corr, 4),
                    pred_mean=round(float(np.mean(pred_cs)), 6),
                    y_mean=round(float(np.mean(y_te)), 6),
                )
            )
            fold_idx += 1

    lane_payload: dict[str, Any] = {
        "horizon": f"{horizon}d",
        "benchmark": benchmark,
        "target": f"excess_ret_{horizon}d_vs_{benchmark}_cs_demeaned",
        "active_peer_count": len(active_peers),
        "active_peers": active_peers,
        "min_train": eff_min_train,
        "test_step": eff_test_step,
        "folds_count": len(folds),
        "median_alpha": float(np.median(chosen_alphas)) if chosen_alphas else None,
        "overall_rmse": round(float(np.mean([f.rmse for f in folds])), 6) if folds else None,
        "overall_hit_rate": round(float(np.mean([f.hit_rate for f in folds])), 4) if folds else None,
        "overall_hit_rate_abs_ref": (
            round(float(np.mean([f.hit_rate_abs_ref for f in folds])), 4) if folds else None
        ),
        "overall_corr": round(float(np.mean([f.corr for f in folds])), 4) if folds else None,
        "folds": [asdict(f) for f in folds],
    }
    status, status_reason = classify_lane_status(lane_payload, policy)
    lane_payload["status"] = status
    lane_payload["status_reason"] = status_reason
    return lane_payload


def evaluate_spdr_walkforward(
    config: dict[str, Any],
    policy: WalkforwardPolicy,
    *,
    histories_override: dict[str, MarketHistory | None] | None = None,
) -> dict[str, Any]:
    benchmark = str(config.get("benchmark_ticker") or "SPY")
    excluded = {str(t).strip() for t in policy.exclude_tickers if str(t).strip()}
    peer_signs = _collect_peer_contracts(config, benchmark, excluded)

    if histories_override is not None:
        histories = histories_override
    else:
        histories = {}
        for ticker in [benchmark, *sorted(peer_signs.keys())]:
            histories[ticker] = fetch_market_history_with_fallback(
                ticker,
                range_str=policy.range_str,
                enable_yahoo=policy.enable_yf,
                enable_twelvedata_fallback=policy.enable_twelvedata_fallback,
            )

    close_df, vol_df, panel_audit = _build_aligned_panels(histories, benchmark, peer_signs, policy)
    lanes: dict[str, Any] = {}
    for h in policy.horizons:
        lanes[f"{h}d"] = evaluate_horizon_walkforward(close_df, vol_df, benchmark, peer_signs, h, policy)

    date_range = (
        [str(close_df.index[0].date()), str(close_df.index[-1].date())]
        if not close_df.empty
        else [None, None]
    )
    lane_status_summary = _build_lane_status_summary(lanes, policy)

    return {
        "schema_version": "1.0.0",
        "benchmark": benchmark,
        "excluded_tickers": sorted(excluded),
        "calendar_rows": int(len(close_df)),
        "date_range": date_range,
        "policy": {
            "horizons": list(policy.horizons),
            "range_str": policy.range_str,
            "max_ffill_days": policy.max_ffill_days,
            "alphas": list(policy.alphas),
            "exclude_tickers": sorted(excluded),
            "enable_yf": policy.enable_yf,
            "enable_twelvedata_fallback": policy.enable_twelvedata_fallback,
            "min_folds_for_status": policy.min_folds_for_status,
            "primary_corr_threshold": policy.primary_corr_threshold,
            "primary_hit_rate_threshold": policy.primary_hit_rate_threshold,
        },
        "lane_status_summary": lane_status_summary,
        "panel_audit": panel_audit,
        "lanes": lanes,
    }


def render_markdown(report: dict[str, Any]) -> str:
    rng = report.get("date_range") or [None, None]
    summary = report.get("lane_status_summary") or {}
    rec_lane = summary.get("recommended_primary_lane")
    lines = [
        "# US SPDR 4-Lane Walk-Forward Report",
        f"- Benchmark: {report.get('benchmark')} | Rows: {report.get('calendar_rows')} | Range: {rng[0]} .. {rng[1]}",
        f"- Excluded tickers: {report.get('excluded_tickers')} | Recommended primary lane: {rec_lane}",
        "",
        "| Lane | Status | Folds | Alpha(med) | RMSE | HitRate(CS) | HitRate(AbsRef) | Corr |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    lanes = report.get("lanes") or {}
    for key in ("1d", "3d", "5d", "20d"):
        lane = lanes.get(key)
        if not isinstance(lane, dict):
            continue
        lines.append(
            f"| {key} | {lane.get('status', 'INSUFFICIENT_DATA')} | {lane.get('folds_count')} | "
            f"{lane.get('median_alpha')} | {lane.get('overall_rmse')} | {lane.get('overall_hit_rate')} | "
            f"{lane.get('overall_hit_rate_abs_ref')} | {lane.get('overall_corr')} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate US SPDR 4-lane walk-forward metrics")
    parser.add_argument("--config", type=Path, default=Path("config/pair_mapping_v1.json"))
    parser.add_argument("--horizons", default="1,3,5,20")
    parser.add_argument("--range", dest="range_str", default="6mo")
    parser.add_argument("--max-ffill-days", type=int, default=1)
    parser.add_argument("--exclude-tickers", default="JPN")
    parser.add_argument("--enable-yf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-twelvedata-fallback", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/spdr_walkforward/report.json"))
    parser.add_argument("--out-md", type=Path, default=Path("artifacts/spdr_walkforward/report.md"))
    args = parser.parse_args()

    parsed_horizons = tuple(
        int(x.strip())
        for x in args.horizons.split(",")
        if x.strip() and int(x.strip()) in HORIZONS
    ) or HORIZONS
    excluded = tuple(x.strip() for x in args.exclude_tickers.split(",") if x.strip())

    policy = WalkforwardPolicy(
        horizons=parsed_horizons,
        range_str=args.range_str,
        max_ffill_days=args.max_ffill_days,
        exclude_tickers=excluded,
        enable_yf=args.enable_yf,
        enable_twelvedata_fallback=args.enable_twelvedata_fallback,
    )

    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = evaluate_spdr_walkforward(config, policy)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = render_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
