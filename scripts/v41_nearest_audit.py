"""H17. Validate constrained nearest-first fills, cash and risk on their own ledger."""
import numpy as np
import pandas as pd
from scripts.v41_continuous import OUT,CACHE,BEGIN,CUT,END,measure,describe,minute_dd
from scripts.v41_continuous_capacity import KEY,audit


def main():
    signals = pd.read_parquet(CACHE/"continuous.parquet")
    flags = pd.read_csv(OUT/"standing-nearest-signals.csv",parse_dates=["entry"],
                        float_precision="round_trip")
    chosen = flags.loc[flags.reserve_cap,KEY+["reserve_cap_risk"]].rename(columns={"reserve_cap_risk":"risk"})
    book = signals.merge(chosen,on=KEY,validate="1:1").sort_values(["exit","symbol"])
    if len(book)!=len(chosen) or (book.reason=="open").any() or not (book.risk>0).all():
        raise ValueError("invalid ledger")
    book["net"] = book.r
    book["balance"] = 10000+(book.risk*book.r).cumsum()
    book["factor"] = book.balance/book.balance.shift(fill_value=10000.)
    dd,floor = minute_dd(book,BEGIN,END)
    expected = pd.read_csv(OUT/"standing-nearest-results.csv").set_index("model").loc["reserve_cap"]
    np.testing.assert_allclose([len(book),book.balance.iloc[-1]/10000-1,dd,floor],
                               expected[["n","ret","dd","floor"]].to_numpy(dtype=float),rtol=1e-10)
    months = pd.date_range(BEGIN,END,freq="MS").strftime("%Y-%m").tolist()
    mc = measure(book,months=months)["touch_25pct"] if len(book)>=100 and book.net.mean()>0 else np.nan
    result = audit(book,"standing-nearest")
    rows = [dict(period="all",mc25=mc,maximum=result.participation.max(),
                 shortfalls=int(result.shortfall.sum()),**describe(book))]
    for label,g in [("early",book[book.entry<CUT]),("later",book[book.entry>=CUT])]:
        rows.append(dict(period=label,**describe(g)))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"standing-nearest-audit.csv",index=False)
    print(summary.iloc[:,:10].round(5).to_string(index=False))


if __name__=="__main__":
    main()
