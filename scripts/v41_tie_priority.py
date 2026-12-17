"""H111. Reverse simultaneous priority before allocating the historical book."""
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, END, ranks
from scripts.v41_cohort import allocate, universe


def compare(g, table, name, **kwargs):
    ordered = g.sort_values(["placed", "priority", "symbol"], ascending=[True, False, True])
    rev = g.assign(priority=ordered.groupby("placed").cumcount())
    eligible = g.loc[[universe.base_asset(s) not in universe.excluded_bases(t, table)
                      for s, t in zip(g.symbol, g.placed)]]
    sizes = eligible.groupby("placed").size()
    for double in (False, True):
        a, b = [allocate(x, table, "h51", double, **kwargs)[0] for x in (g, rev)]
        common = a.index.intersection(b.index)
        counts = a.groupby("placed").size().reindex(sizes.index, fill_value=0)
        yield dict(policy=name, double=double, candidates=len(g),
                   raw_tied=g.placed.duplicated(False).sum(), tied_minutes=(sizes>1).sum(),
                   tied_candidates=sizes[sizes>1].sum(), partial=((counts>0)&(counts<sizes)).sum(),
                   original=len(a), added=len(b.index.difference(a.index)),
                   removed=len(a.index.difference(b.index)),
                   resized=((a.loc[common,"risk"]-b.loc[common,"risk"]).abs()>1e-8).sum(),
                   delta_usdt=b.balance.iloc[-1]-a.balance.iloc[-1])


def main():
    g = sized_signals()
    table = ranks(OUT/"historical-ranks.csv", BEGIN, END)
    rows = list(compare(g, table, "all"))
    pool = set(pd.read_csv(BASE/"seed.csv").symbol)-set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    rates = pd.read_csv(OUT/"h80-funding-panel.csv", parse_dates=["entry","placed","rate_time"])
    d = g[g.symbol.isin(pool)].merge(rates, on=["symbol","entry","placed"], how="left", validate="1:1")
    if len(pool)!=516 or d.rate.isna().any() or not (d.placed-d.rate_time).between(
            pd.Timedelta(minutes=1), pd.Timedelta(hours=12)).all():
        raise ValueError("invalid pool or funding clock")
    rows.extend(compare(d, table, "preflight"))
    rows.extend(compare(d, table, "joint", reduced_risk=d.index[d.rate.lt(0)], total_fraction=.0125))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"h111-tie-priority.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
