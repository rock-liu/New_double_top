from scripts.v41_tie_priority import sized_signals, BASE, OUT, BEGIN, END, ranks, pd
from scripts.v41_wait_rebuilt import CUT, summarize
from scripts.v41_wait_size_feedback import scenario


def main():
    g = sized_signals()
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)-set(pd.read_csv(OUT/"h96-preflight.csv").symbol)
    rates = pd.read_csv(OUT/"h80-funding-panel.csv", parse_dates=["entry","placed","rate_time"])
    g = g[g.symbol.isin(roster)].merge(rates, on=["symbol","entry","placed"], how="left", validate="1:1")
    if g.rate.isna().any() or not (g.placed-g.rate_time).between(
            pd.Timedelta(minutes=1), pd.Timedelta(hours=12)).all():
        raise ValueError("invalid funding clock")
    for field in ("fee","funding","slip"):
        g[field] *= .06*g.peak/g.unit
    caps = pd.concat([pd.read_csv(OUT/file, parse_dates=["entry","stamp"],float_precision="round_trip")
                      for file in ["h75-market-capacity.csv","h88-added-market-capacity.csv"]])
    caps = caps.set_index(["symbol","entry"]).sort_index()
    table = ranks(OUT/"historical-ranks.csv", BEGIN, END)
    ordered = g.sort_values(["placed","priority","symbol"], ascending=[True,False,True])
    rev = g.assign(priority=ordered.groupby("placed").cumcount())
    from scripts.v41_cohort import allocate
    from scripts.v41_market_capacity import inspect
    books = [allocate(rev,table,"h51",stress,total_fraction=.0125,reduced_risk=g.index[g.rate.lt(0)])[0]
             for stress in (False,True)]
    union = pd.concat(books).drop_duplicates(["symbol","entry"])
    missing = union[~pd.MultiIndex.from_frame(union[["symbol","entry"]]).isin(caps.index)]
    if len(missing):
        inspect(missing,"h111-added")
        added = pd.read_csv(OUT/"h111-added-market-capacity.csv",parse_dates=["entry","stamp"],
                            float_precision="round_trip")
        caps = pd.concat([caps, added.set_index(["symbol","entry"])]).sort_index()
    output = []
    for name, d in [("original",g), ("reverse",rev)]:
        (a,k,s),(b,l,t) = [scenario(d,table,caps,double,total_fraction=.0125,
                                    reduced_risk=g.index[g.rate.lt(0)]) for double in (False,True)]
        for period,start in [("full",BEGIN),("later",CUT)]:
            output.append(dict(arm=name,period=period,short_full=s,double_short_full=t,
                               **summarize(a,b,start)))
    result = pd.DataFrame(output)
    result.to_csv(OUT/"h111-feedback.csv",index=False)
    print(result[["arm","period","n","mean","lo","dd","stress_mean","usd","short_full"]].to_string(index=False))


if __name__ == "__main__":
    main()

