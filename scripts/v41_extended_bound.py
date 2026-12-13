"""H15. Omniscient upper bound on order count, not achievable performance."""
import pandas as pd
from scripts.v41_continuous import OUT, universe, calendar
from scripts.v41_bound import maximum


def main():
    table = calendar()
    d = pd.read_csv(OUT/"continuous-signals.csv",parse_dates=["entry","exit"])
    d["placed"] = d.entry.dt.floor("4h")
    assert len(d)==512 and d.exit.notna().all()
    rows = []
    for col,actual in [("entry",int(d.selected.sum())),
                       ("placed",int(pd.read_csv(OUT/"commitment-signals.csv").reserve.sum()))]:
        g = d[[universe.base_asset(r.symbol) not in universe.excluded_bases(getattr(r,col),table)
               for r in d.itertuples()]].sort_values(col)
        assert not (g.groupby("symbol").exit.shift()>g[col]).any()
        upper = maximum(list(zip(g[col],g.exit)),10)
        assert actual<=upper
        rows.append(dict(start=col,candidates=len(d),eligible=len(g),upper=upper,actual=actual,
                         required_gain=max(0,300-actual),headroom=upper-actual))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"extended-bound.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
