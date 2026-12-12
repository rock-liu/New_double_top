"""S01: historical spot comparison only. Never read account data."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from urllib.error import HTTPError
from urllib.parse import quote
import io

import numpy as np
import pandas as pd
from dtbacktest import store
from scripts.v4_failure_audit import FOUR, bars
from scripts.v41_metrics import OUT, CACHE

SPOT = CACHE / "spot"


def fetch(key):
    sym, month = key
    name = f"{sym}-4h-{month}.zip"
    path = SPOT / name
    url = quote(f"{store.S3_HOST}/{store.S3_BUCKET}/data/spot/monthly/klines/{sym}/4h/{name}", safe=":/")
    try:
        if path.exists() and path.with_suffix(".sha").exists():
            data, expected = path.read_bytes(), path.with_suffix(".sha").read_text()
        else:
            try:
                data = store._get(url, retries=2, timeout=10)
            except HTTPError as e:
                if e.code == 404:
                    return "no_archive"
                raise
            expected = store._get(url+".CHECKSUM", retries=2, timeout=10).decode().split()[0]
        if sha256(data).hexdigest() != expected:
            return "checksum_error"
        path.write_bytes(data)
        path.with_suffix(".sha").write_text(expected)
        return decode(data, month)
    except Exception as exc:
        return type(exc).__name__


def decode(data, month):
    d = pd.read_csv(io.BytesIO(data), compression="zip", header=None, names=store.KLINE_COLS)
    unit = "us" if month >= "2025-01" else "ms"
    d.index = pd.to_datetime(d.open_time, unit=unit, utc=True)
    closes = pd.to_datetime(d.close_time, unit=unit, utc=True)
    if (not d.index.is_unique or not (d.index.strftime("%Y-%m") == month).all()
            or not (d.index.floor("4h") == d.index).all()
            or not (closes == d.index + FOUR - pd.Timedelta(1, unit=unit)).all()):
        return "invalid_times"
    return d


def paired(f, s):
    for b in (f, s):
        fields = [b.open, b.close, b.quote_volume]
        if not np.isfinite(fields).all() or min(fields) <= 0:
            return "invalid_prices", np.nan
    if not 0.8 <= f.open / s.open <= 1.25:
        return "check_identity", np.nan
    return "ok", f.close/f.open - s.close/s.open


def collect():
    SPOT.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(OUT/"features-joined.csv", parse_dates=["entry"])
    d["bar"] = d.entry.dt.floor("4h") - FOUR
    keys = [(r.symbol, r.bar.strftime("%Y-%m")) for r in d.itertuples()]
    unique = sorted({k for k in keys if not k[0].startswith("1000")})
    with ThreadPoolExecutor(6) as pool:
        archives = dict(zip(unique, pool.map(fetch, unique)))
    for _ in range(3):
        retry = [k for k,v in archives.items() if isinstance(v,str) and v=="RuntimeError"]
        if not retry:
            break
        with ThreadPoolExecutor(2) as pool:
            archives.update(zip(retry, pool.map(fetch, retry)))
    rows = []
    for r, key in zip(d.itertuples(), keys):
        data = archives.get(key, "multiplier")
        if isinstance(data, str):
            status, diff = data, np.nan
        elif r.bar not in data.index:
            status, diff = "missing_bar", np.nan
        else:
            status, diff = paired(bars(r.symbol).loc[r.bar], data.loc[r.bar])
        rows.append((r.symbol, r.entry, r.bar, status, diff))
    audit = pd.DataFrame(rows, columns=["symbol","entry","bar","status","diff_return"])
    print(audit.status.value_counts())
    audit.to_csv(OUT/"spot-input.csv", index=False)


def report():
    from scripts.v41_flow import compare
    audit = pd.read_csv(OUT/"spot-input.csv", parse_dates=["entry","bar"])
    assert audit.status.isin(["ok","no_archive","missing_bar","invalid_prices",
                              "check_identity","multiplier"]).all()
    assert (audit.bar + FOUR == audit.entry.dt.floor("4h")).all()
    d = pd.read_csv(OUT/"features-joined.csv", parse_dates=["entry","exit"])
    d = d.merge(audit, on=["symbol","entry"], how="outer", validate="1:1", indicator=True)
    assert d._merge.eq("both").all()
    matched = d.status.eq("ok")
    assert matched.equals(d.diff_return.notna())
    compare(d, {"matched":matched, "positive":d.diff_return.gt(0),
                "nonpositive":d.diff_return.le(0), "unmatched":~matched}, "spot")


if __name__ == "__main__":
    collect()
    report()
