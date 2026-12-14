"""H54. Compare frozen order sizes with chronological same-side prints, not simulated fills."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import numpy as np
import pandas as pd
from scripts.v41_tape_panel import source, SLICES, reconcile, daily, CACHE, OUT

STORE = CACHE / "h54-tape"
MINUTE = pd.Timedelta(minutes=1)


def selected(all_stops=False):
    legs = pd.read_csv(OUT / "h51-market-capacity.csv", parse_dates=["entry", "stamp"],
                       float_precision="round_trip")
    exceptions = legs[legs.above_direction]
    stops = legs[legs.reason == "stop"].sort_values(
        ["ratio", "stamp", "symbol"], ascending=[False, True, True])
    d = stops if all_stops else pd.concat([exceptions, stops.head(24)], ignore_index=True)
    if len(legs) != 758 or len(d) != (318 if all_stops else 30) or d.duplicated(["symbol", "stamp", "side"]).any():
        raise ValueError("unexpected H51 selection")
    history = pd.read_parquet(CACHE / "h48-market.parquet",
                              columns=["symbol", "entry", "exit", "stop", "peak", "be_time"])
    book = d.merge(history.dropna(subset=["entry"]), on=["symbol", "entry"],
                   how="left", validate="m:1")
    expected = np.where(book.be_time.isna(), 1.01, .95) * book.peak
    np.testing.assert_allclose(book.stop, expected, rtol=1e-12, atol=0)
    if book.stop.isna().any() or not book.stamp.eq(
            book.entry.where(book.side == "sell", book.exit - MINUTE)).all():
        raise ValueError("legs do not match frozen ledger")
    return book


def tape_slice(sym, stamp):
    start = stamp.value // 60_000_000_000
    if (stamp + MINUTE).date() != stamp.date():
        raise ValueError("cross-day requires another archive")
    path = STORE / f"{sym}-{start}.parquet"
    meta = path.with_suffix(".sha")
    if path.exists() and meta.exists():
        digest, check = meta.read_text().split()
        if sha256(path.read_bytes()).hexdigest() != check:
            raise ValueError("changed local slice")
        tape = pd.read_parquet(path)
    else:
        tape, digest = source(sym, stamp.date(), {start, start + 1})
        tmp = path.with_suffix(".tmp")
        tape.to_parquet(tmp, index=False)
        tmp.replace(path)
        meta.write_text(digest + " " + sha256(path.read_bytes()).hexdigest())
    bars, checksum = daily(sym, stamp.date())
    for i in [0, 1]:
        bar = bars.loc[stamp + i * MINUTE]
        part = tape[tape.time // 60000 == start + i]
        if part.empty and i and bar["count"] == bar.volume == bar.taker_buy_volume == 0:
            continue
        reconcile(part, bar)
    if not tape.time.is_monotonic_increasing or not tape.id.is_unique:
        raise ValueError("tape order")
    return tape, digest, checksum


def flow(tape, start_ms, quantity, sell, stop=None):
    if not np.isfinite(quantity) or quantity <= 0 or (sell and stop is not None):
        raise ValueError("invalid direction or quantity")
    end = start_ms + 60000
    current = tape[tape.time.between(start_ms, end - 1)]
    if current.empty or not tape.time.is_monotonic_increasing:
        raise ValueError("empty or unsorted minute")
    origin = start_ms
    hit_price = np.nan
    if stop is not None:
        hit = current[current.price >= stop]
        if hit.empty:
            raise ValueError("trigger missing")
        origin = int(hit.time.iloc[0]) + 1
        hit_price = hit.price.iloc[0]
    pool = tape[(tape.is_buyer_maker == sell) & (tape.time >= origin)
                & (tape.time < origin + 60000)]
    totals = pool.qty.cumsum()
    enough = totals >= quantity * (1 - 1e-12)
    wait = np.nan
    vwap = np.nan
    if enough.any():
        wait = int(pool.time[enough].iloc[0]) - origin
        consumed = (quantity - totals.shift(fill_value=0.)).clip(lower=0).clip(upper=pool.qty)
        vwap = (consumed * pool.price).sum() / quantity
    window = tape[tape.time.between(origin, origin + 59999)]
    return dict(hit_price=hit_price, offset_ms=origin-start_ms, peak60=window.price.max(),
                remaining=pool.loc[pool.time < end, "qty"].sum(),
                q1=pool.loc[pool.time < origin + 1000, "qty"].sum(),
                q10=pool.loc[pool.time < origin + 10000, "qty"].sum(),
                q60=pool.qty.sum(), wait_ms=wait, vwap=vwap)


def audit(t):
    tape, digest, checksum = tape_slice(t.symbol, t.stamp)
    if checksum != t.sha256:
        raise ValueError("minute archive mismatch")
    sell = t.side == "sell"
    start = t.stamp.value // 1_000_000
    minute = tape[tape.time.between(start, start+59999)]
    np.testing.assert_allclose(minute.loc[minute.is_buyer_maker == sell, "qty"].sum(),
                               t.reference, atol=1e-9, rtol=1e-10)
    stop = t.stop if t.reason == "stop" else None
    base = minute.price.iloc[0]
    np.testing.assert_allclose(base if stop is None else max(base, stop), t.price, rtol=1e-10, atol=0)
    values = flow(tape, start, t.quantity, sell, stop)
    return dict(symbol=t.symbol, entry=t.entry, stamp=t.stamp, reason=t.reason, side=t.side,
                quantity=t.quantity, reference=t.reference, price=t.price, stop=stop,
                moved=pd.notna(t.be_time) if stop is not None else None, **values,
                trade_sha=digest, minute_sha=checksum)


def collect(data, fn):
    jobs = list(data.itertuples())
    for workers in [4, 2, 1]:
        failed = []
        with ThreadPoolExecutor(workers) as pool:
            tasks = [(t, pool.submit(fn, t)) for t in jobs]
            for t, future in tasks:
                try:
                    yield future.result()
                except Exception as exc:
                    failed.append(t)
                    print(t.symbol, type(exc).__name__, str(exc)[:180], flush=True)
        if not failed:
            return
        jobs = failed
    raise RuntimeError([t.symbol for t in failed])


def main(all_stops=False):
    STORE.mkdir(parents=True, exist_ok=True)
    SLICES.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(collect(selected(all_stops), audit)).sort_values(["stamp", "symbol", "side"])
    if len(d) != (318 if all_stops else 30):
        raise ValueError("missing legs")
    d.to_csv(OUT / ("h56-stops.csv" if all_stops else "h54-post-trigger.csv"), index=False)
    for label, g in d.groupby(d.reason.eq("stop")):
        print("stop" if label else "exceptions", len(g),
              {c: int((g[c] < g.quantity * (1 - 1e-12)).sum())
               for c in ["q1", "q10", "remaining", "q60"]})


if __name__ == "__main__":
    import sys
    main("--all-stops" in sys.argv)
