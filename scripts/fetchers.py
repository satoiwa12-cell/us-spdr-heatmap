from pathlib import Path

DEFAULT_HISTORY_FILE = Path("data/history/spdr/observations.jsonl")


def _load_history_jsonl_series(
    history_file: Path,
    ticker: str,
    benchmark: str,
    *,
    corr_hint: float | None = None,
    max_rows: int = 60,
) -> TickerSeries | None:
    if not history_file.exists():
        return None

    matched: list[dict[str, Any]] = []
    try:
        for line in history_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            if ticker == benchmark:
                if row.get("kind") != "benchmark":
                    continue
            else:
                if row.get("kind") != "tile" or row.get("ticker") != ticker:
                    continue
            matched.append(row)
    except Exception:
        return None

    if not matched:
        return None

    matched.sort(key=lambda r: str(r.get("frame_date") or ""))
    window = matched[-max_rows:]

    dates: list[str] = []
    closes: list[float | None] = []
    volumes: list[float | None] = []
    last_as_of: str | None = None
    last_lag: int | None = None
    resolved_hint = 1.0 if ticker == benchmark else corr_hint
    any_live = False

    for row in window:
        f_date = str(row.get("frame_date") or "").strip()
        ret_1d = row.get("ret_1d")
        if not f_date or not isinstance(ret_1d, (int, float)) or not math.isfinite(float(ret_1d)):
            continue
        prev_c = closes[-1] if closes else 100.0
        dates.append(f_date)
        closes.append(round((prev_c or 100.0) * (1.0 + float(ret_1d)), 6))
        vol_r = row.get("vol_ratio")
        volumes.append(float(vol_r) if isinstance(vol_r, (int, float)) else None)
        last_as_of = str(row.get("as_of") or f_date)
        lag_val = row.get("lag_bdays")
        last_lag = lag_val if isinstance(lag_val, int) else None
        if row.get("source_space") == "live":
            any_live = True
        if resolved_hint is None and isinstance(row.get("corr_spy"), (int, float)):
            resolved_hint = float(row["corr_spy"])

    if not dates:
        return None

    return TickerSeries(
        ticker=ticker,
        as_of=last_as_of,
        lag_bdays=last_lag,
        closes=closes,
        volumes=volumes,
        missing=False,
        corr_spy_hint=resolved_hint,
        corr_source="rolling_20d" if any_live else ("hint_seed" if resolved_hint is not None else "missing"),
        ret_space="raw_price" if any_live else "archive_seed",
        latest_is_ffilled=False,
    )
