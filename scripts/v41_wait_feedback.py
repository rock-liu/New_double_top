"""H77. Replay budget feedback using H76's fixed execution stress scenarios."""
import numpy as np
import pandas as pd
from scripts.v41_wait_rebuilt import sized_signals, BASE, OUT, BEGIN, CUT, END, allocate, ranks, summarize
from scripts.v41_stop_stress import KEY, reprice


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    g = g[g.symbol.isin(roster)].reset_index(drop=True)
    for name in ("fee","funding","slip"):
        g[name] *= .06*g.peak/g.unit
    np.testing.assert_allclose(reprice(g,g["first"],g.price).r,g.r,atol=1e-10)
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    legs = pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"],float_precision="round_trip")
    stops = pd.read_csv(OUT/"h76-stops.csv",parse_dates=["entry","stamp"],float_precision="round_trip")
    panel = g.merge(stops[KEY+["adverse"]],on=KEY,how="left",validate="1:1")
    stressed = reprice(g,g["first"],panel.adverse.fillna(g.price)).drop(columns="net")
    flagged = legs[legs.above_direction][KEY].drop_duplicates()
    known = pd.MultiIndex.from_frame(legs[KEY].drop_duplicates())
    flagged_mask = pd.MultiIndex.from_frame(stressed[KEY]).isin(pd.MultiIndex.from_frame(flagged))
    stressed.loc[flagged_mask,["r","stress"]] = stressed.loc[flagged_mask,["r","stress"]].clip(upper=-1.10)
    rows=[]
    ref = legs.groupby(KEY)["reference"].min()
    base, _ = allocate(g,table,"h51")
    for policy, cand in [("base",g),("joint",stressed)]:
        a,_ = allocate(cand,table,"h51")
        b,_ = allocate(cand,table,"h51",True)
        for period,start in [("full",BEGIN),("later",CUT)]:
            d = a[a.entry>=start]
            dd = b[b.entry>=start]
            keys = pd.MultiIndex.from_frame(d[KEY])
            db_keys = pd.MultiIndex.from_frame(dd[KEY])
            rows.append(dict(policy=policy,period=period,
                             unseen=int((~keys.isin(known)).sum()),unseen_double=int((~db_keys.isin(known)).sum()),
                             historical_min_volume_exceptions=int((d.risk.to_numpy()/d.unit.to_numpy()>ref.reindex(keys).to_numpy()).sum()),
                             new_vs_base=int((~d.index.isin(base.index)).sum()),
                             **summarize(a,b,start)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"h77-feedback.csv",index=False)
    print(out[["policy","period","n","mean","lo","dd","stress_mean","ret","new_vs_base","unseen","unseen_double",
               "historical_min_volume_exceptions"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

