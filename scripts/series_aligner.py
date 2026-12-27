from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class AlignedSeries:
    dates: list[str]
    closes: list[float | None]
    volumes: list[float | None]
    effective_as_of: str | None
    ffill_steps_used: int
    latest_is_ffilled: bool
    missing_days_count: int


def align_series_to_calendar(
    calendar_dates: Sequence[str],
    series_dates: Sequence[str],
    closes: Sequence[float | None],
    volumes: Sequence[float | None],
    *,
    max_ffill_days: int = 1,
) -> AlignedSeries:
    if not calendar_dates:
        return AlignedSeries([], [], [], None, 0, False, 0)

    by_date: dict[str, tuple[float | None, float | None]] = {}
    for d, c, v in zip(series_dates, closes, volumes):
        if isinstance(d, str) and d:
            by_date[d] = (c, v)

    aligned_closes: list[float | None] = []
    aligned_vols: list[float | None] = []
    last_close: float | None = None
    last_vol: float | None = None
    last_observed_date: str | None = None
    streak_ffill = 0
    total_ffill = 0
    missing_days = 0
    latest_is_ffilled = False

    for idx, d in enumerate(calendar_dates):
        obs = by_date.get(d)
        if obs is not None and obs[0] is not None:
            c_val, v_val = obs
            aligned_closes.append(c_val)
            aligned_vols.append(v_val)
            last_close = c_val
            last_vol = v_val if v_val is not None else last_vol
            last_observed_date = d
            streak_ffill = 0
            latest_is_ffilled = False
        else:
            if last_close is not None and streak_ffill < max_ffill_days:
                streak_ffill += 1
                total_ffill += 1
                aligned_closes.append(last_close)
                aligned_vols.append(last_vol)
                if idx == len(calendar_dates) - 1:
                    latest_is_ffilled = True
            else:
                missing_days += 1
                aligned_closes.append(None)
                aligned_vols.append(None)
                if idx == len(calendar_dates) - 1:
                    latest_is_ffilled = False

    return AlignedSeries(
        dates=list(calendar_dates),
        closes=aligned_closes,
        volumes=aligned_vols,
        effective_as_of=last_observed_date,
        ffill_steps_used=total_ffill,
        latest_is_ffilled=latest_is_ffilled,
        missing_days_count=missing_days,
    )

