from __future__ import annotations

import math
from typing import Any

HORIZONS: dict[str, int] = {
    "1D": 1,
    "3D": 3,
    "5D": 5,
    "20D": 20,
}

HORIZON_SOURCE_POLICY: dict[str, dict[str, Any]] = {
    "1D": {"preferred": ("live_yf", "archive_raw"), "min_obs": 2, "allow_seed_fallback": False},
    "3D": {"preferred": ("live_yf", "archive_raw"), "min_obs": 4, "allow_seed_fallback": False},
    "5D": {"preferred": ("live_yf", "archive_raw"), "min_obs": 6, "allow_seed_fallback": False},
    "20D": {"preferred": ("live_yf", "archive_raw"), "min_obs": 21, "allow_seed_fallback": False},
}


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def normalize_sign(sign: Any, default: float = 1.0) -> float:
    if not is_finite_number(sign):
        return -1.0 if default < 0 else 1.0
    return -1.0 if float(sign) < 0 else 1.0


def compute_period_return(closes: list[float | None], steps: int) -> float | None:
    if steps <= 0 or len(closes) <= steps:
        return None
    latest = closes[-1]
    base = closes[-(steps + 1)]
    if not is_finite_number(latest) or not is_finite_number(base) or float(base) == 0.0:
        return None
    return round((float(latest) / float(base)) - 1.0, 6)


def compute_vol_ratio(volumes: list[float | None], window: int = 20) -> float | None:
    if not volumes:
        return None
    latest = volumes[-1]
    if not is_finite_number(latest):
        return None
    hist = [float(v) for v in volumes[-(window + 1) : -1] if is_finite_number(v) and float(v) > 0.0]
    if not hist:
        return None
    avg = sum(hist) / len(hist)
    if avg == 0.0:
        return None
    return round(float(latest) / avg, 4)


def compute_rolling_corr(
    series_a: list[float | None],
    series_b: list[float | None],
    window: int = 20,
    min_pairs: int = 15,
) -> float | None:
    n = min(len(series_a), len(series_b))
    if n < 2 or window < 2:
        return None

    start_idx = max(1, n - window)
    pairs: list[tuple[float, float]] = []
    for i in range(start_idx, n):
        a_prev, a_curr = series_a[i - 1], series_a[i]
        b_prev, b_curr = series_b[i - 1], series_b[i]
        if (
            is_finite_number(a_prev)
            and is_finite_number(a_curr)
            and is_finite_number(b_prev)
            and is_finite_number(b_curr)
            and float(a_prev) != 0.0
            and float(b_prev) != 0.0
        ):
            pairs.append(((float(a_curr) / float(a_prev)) - 1.0, (float(b_curr) / float(b_prev)) - 1.0))

    if len(pairs) < min_pairs:
        return None

    mean_a = sum(x for x, _ in pairs) / len(pairs)
    mean_b = sum(y for _, y in pairs) / len(pairs)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in pairs)
    var_a = sum((x - mean_a) ** 2 for x, _ in pairs)
    var_b = sum((y - mean_b) ** 2 for _, y in pairs)
    denom = math.sqrt(var_a * var_b)
    if denom == 0.0:
        return None
    return round(cov / denom, 4)


def compute_rs_safe(
    ret: float | None,
    bm_ret: float | None,
    bm_status: str = "OK",
    *,
    allow_carry_audit: bool = False,
    bm_carry_ret: float | None = None,
) -> tuple[float | None, str]:
    if not is_finite_number(ret):
        return None, "MISSING_RET"
    if bm_status == "OK" and is_finite_number(bm_ret):
        return round(float(ret) - float(bm_ret), 6), "BM_EXACT"
    if allow_carry_audit and is_finite_number(bm_carry_ret):
        return None, "BM_CARRY_AUDIT_ONLY"
    return None, f"BM_{bm_status}"


def build_horizons_diagnostics(
    asset_closes: list[float | None],
    bench_closes: list[float | None],
    *,
    is_missing: bool,
    sign: float = 1.0,
    ret_space: str = "raw_price",
    bench_missing: bool = False,
) -> dict[str, dict[str, Any]]:
    effective_sign = normalize_sign(sign, default=1.0)
    is_synthetic_seed = ret_space == "archive_seed"
    diag: dict[str, dict[str, Any]] = {}

    for label, steps in HORIZONS.items():
        if is_missing:
            diag[label] = {
                "source_space": "missing",
                "rs_status": "MISSING_ASSET",
                "adj_rs": None,
                "signal": "UNAVAILABLE",
            }
            continue

        raw_ret = compute_period_return(asset_closes, steps)
        bench_ret = None if bench_missing else compute_period_return(bench_closes, steps)
        adj_ret = round(float(raw_ret) * effective_sign, 6) if is_finite_number(raw_ret) else None
        bm_status = "MISSING" if not is_finite_number(bench_ret) else "OK"
        _, rs_status = compute_rs_safe(raw_ret, bench_ret, bm_status)
        adj_rs, _ = compute_rs_safe(adj_ret, bench_ret, bm_status)

        if is_synthetic_seed and steps > 1:
            signal_state = "OBSERVE_ONLY_SEED"
        elif adj_ret is None:
            signal_state = "INSUFFICIENT_HISTORY"
        else:
            signal_state = "NONE"

        diag[label] = {
            "source_space": ret_space,
            "rs_status": rs_status,
            "adj_rs": adj_rs,
            "signal": signal_state,
        }
    return diag


def build_horizons_payload(
    asset_closes: list[float | None],
    bench_closes: list[float | None],
    vol_ratio: float | None,
    *,
    is_missing: bool,
    sign: float = 1.0,
    ret_space: str = "raw_price",
    bench_missing: bool = False,
) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    effective_sign = normalize_sign(sign, default=1.0)
    diag = build_horizons_diagnostics(
        asset_closes,
        bench_closes,
        is_missing=is_missing,
        sign=effective_sign,
        ret_space=ret_space,
        bench_missing=bench_missing,
    )

    for label, steps in HORIZONS.items():
        if is_missing:
            payload[label] = {
                "ret": None,
                "rs": None,
                "vol_ratio": None,
                "signal": "UNAVAILABLE",
            }
            continue

        raw_ret = compute_period_return(asset_closes, steps)
        bench_ret = None if bench_missing else compute_period_return(bench_closes, steps)
        adj_ret = round(float(raw_ret) * effective_sign, 6) if is_finite_number(raw_ret) else None
        bm_status = "MISSING" if not is_finite_number(bench_ret) else "OK"
        rs, _ = compute_rs_safe(raw_ret, bench_ret, bm_status)

        payload[label] = {
            "ret": adj_ret,
            "rs": rs,
            "vol_ratio": vol_ratio,
            "signal": diag[label]["signal"],
        }
    return payload
