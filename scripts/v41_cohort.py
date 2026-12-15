"""H57 and H58. Test the notional floor and simultaneous-entry dependence separately."""
import heapq
import numpy as np
import pandas as pd
from scripts.v41_budget import activate, scale, ranks, CACHE, OUT, BEGIN, END
from scripts.v41_continuous import CUT, universe, reserve
from scripts.v41_joint_stress import components, metrics


def signals():
    g = pd.read_parquet(CACHE / "h48-market.parquet").dropna(subset=["entry"]).reset_index(drop=True)
    x = pd.read_csv(OUT / "h51-limits.csv", parse_dates=["entry", "observed"], float_precision="round_trip")
    d = scale(activate(g, 1), x)
    d["confirm_close"] = x.confirm_close
    if len(d) != 511 or d.placed.dt.floor("4h").ne(d.window).any():
        raise ValueError("confirmation mismatch")
    return d


def allocate(g, table, mode, double=False, *, reduced_risk=(), total_fraction=.025):
    if mode not in ("h51", "h57", "h58") or not g.index.is_unique:
        raise ValueError("invalid policy or ids")
    if not 0 < total_fraction <= .025:
        raise ValueError("invalid total risk fraction")
    outstanding, rows = [], []
    reduced_risk = set(reduced_risk)
    day, last_window = None, None
    equity = 10000.
    skips = 0

    def roll(ts):
        nonlocal day, opening, streak, halted
        date = ts.tz_convert("Asia/Shanghai").date()
        if date != day:
            day, opening, streak, halted = date, equity, 0, False

    def settle():
        nonlocal equity, streak, halted
        when, _, idx, amount = heapq.heappop(outstanding)
        roll(when)
        r = g.at[idx, "stress" if double else "r"]
        equity += r * amount
        streak = streak + 1 if r < 0 else 0
        halted |= streak >= 5 or equity <= .9 * opening
        rows.append((idx, amount, equity, r))

    opening, streak, halted = equity, 0, False
    fields = ["placed", "priority", "symbol", "unit", "cap", "confirm_close", "window"]
    data = g[fields].sort_values(fields[:3], ascending=[True, False, True])
    for t in data.itertuples():
        while outstanding and outstanding[0][0] <= t.placed:
            settle()
        roll(t.placed)
        if (halted or equity <= 2500 or len(outstanding) >= 10
                or universe.base_asset(t.symbol) in universe.excluded_bases(t.placed, table)
                or any(o[1] == t.symbol for o in outstanding)):
            continue
        fraction = .00125 if t.Index in reduced_risk else .0025
        amount = min(fraction * equity, total_fraction * equity - sum(o[3] for o in outstanding), t.cap)
        if amount <= 0:
            continue
        if (mode == "h57" and amount / t.unit * t.confirm_close < 5
                or mode == "h58" and t.window == last_window):
            skips += 1
            continue
        last_window = t.window
        heapq.heappush(outstanding, (g.at[t.Index, "exit"], t.symbol, t.Index, amount))
    while outstanding:
        settle()
    ledger = pd.DataFrame(rows, columns=["idx", "risk", "balance", "net"]).set_index("idx").join(g)
    return ledger, skips


def summarize(book, double, start):
    d = book[book.entry >= start].copy()
    b = double[double.entry >= start]
    grouped = d.groupby(components(d)).r.sum()
    s = metrics(d.assign(affected=True), start)
    s.pop("affected")
    s.pop("fixed_stress_ret")
    s["stress_mean"] = b.net.mean()
    return dict(**s, double_n=len(b), events=len(grouped),
                top3=grouped.nlargest(3).sum()/d.r.sum() if d.r.sum() > 0 else np.nan,
                weighted=(d.r * d.risk).sum() / d.risk.sum(), usd=(d.r * d.risk).sum())


def main():
    g = signals()
    table = ranks(OUT / "historical-ranks.csv", BEGIN, END)
    result = []
    for mode in ["h51", "h57", "h58"]:
        a, skips = allocate(g, table, mode)
        b, _ = allocate(g, table, mode, True)
        if mode == "h51":
            for d, stress in [(a, False), (b, True)]:
                ref, _ = reserve(g, stress, table, size_cap=True)
                pd.testing.assert_frame_equal(d[["risk", "balance", "net"]], ref[["risk", "balance", "net"]],
                                              check_exact=True)
            base = a
        else:
            a[["symbol", "placed", "entry", "exit", "risk", "r", "balance"]].to_csv(
                OUT / (mode + "-book.csv"), index=False)
        for period, start in [("full", BEGIN), ("later", CUT)]:
            old = base[base.entry >= start]
            new = a[a.entry >= start]
            lost = old[~old.index.isin(new.index)]
            result.append(dict(mode=mode, period=period, skips_full=skips, removed=len(lost),
                               removed_r=lost.r.sum(), removed_usd=(lost.risk*lost.r).sum(),
                               added=(~new.index.isin(old.index)).sum(), **summarize(a, b, start)))
    summary = pd.DataFrame(result)
    summary.to_csv(OUT / "h57-h58-cohorts.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
