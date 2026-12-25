from __future__ import annotations

import math
from typing import Any

HORIZONS: dict[str, int] = {
    "1D": 1,
    "3D": 3,
    "5D": 5,
    "20D": 20,
}


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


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
    hist = [float(v) for v in volumes[-(window + 1):-1] if is_finite_number(v) and float(v) > 0.0]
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
) -> float | None:
    n = min(len(series_a), len(series_b))
    if n < window + 1 or window < 2:
        return None

    returns_a: list[float] = []
    returns_b: list[float] = []
    start_idx = max(1, n - window)
    for i in range(start_idx, n):
        a_prev, a_curr = series_a[i - 1], series_a[i]
        b_prev, b_curr = series_b[i - 1], series_b[i]
        if not (
            is_finite_number(a_prev)
            and is_finite_number(a_curr)
            and is_finite_number(b_prev)
            and is_finite_number(b_curr)
            and float(a_prev) != 0.0
            and float(b_prev) != 0.0
        ):
            return None
        returns_a.append((float(a_curr) / float(a_prev)) - 1.0)
        returns_b.append((float(b_curr) / float(b_prev)) - 1.0)

    mean_a = sum(returns_a) / len(returns_a)
    mean_b = sum(returns_b) / len(returns_b)
    cov = sum((a - mean_a) * (b - mean_b) for a, b in zip(returns_a, returns_b))
    var_a = sum((a - mean_a) ** 2 for a in returns_a)
    var_b = sum((b - mean_b) ** 2 for b in returns_b)
    denom = math.sqrt(var_a * var_b)
    if denom == 0.0:
        return None
    return round(cov / denom, 4)


def build_horizons_payload(
    asset_closes: list[float | None],
    bench_closes: list[float | None],
    vol_ratio: float | None,
    *,
    is_missing: bool,
    sign: float = 1.0,
) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    effective_sign = -1.0 if is_finite_number(sign) and float(sign) < 0 else 1.0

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
        bench_ret = compute_period_return(bench_closes, steps)
        adj_ret = round(raw_ret * effective_sign, 6) if raw_ret is not None else None
        rs = round(adj_ret - bench_ret, 6) if (adj_ret is not None and bench_ret is not None) else None
        payload[label] = {
            "ret": adj_ret,
            "rs": rs,
            "vol_ratio": vol_ratio,
            "signal": "NONE",
        }
    return payload
