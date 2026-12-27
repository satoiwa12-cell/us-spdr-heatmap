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
        rs = round(raw_ret - bench_ret, 6) if (raw_ret is not None and bench_ret is not None) else None
        payload[label] = {
            "ret": adj_ret,
            "rs": rs,
            "vol_ratio": vol_ratio,
            "signal": "NONE",
        }
    return payload
