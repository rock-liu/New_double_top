"""H68. Halve the account-risk ceiling for the lowest turnover tier."""
import numpy as np
import pandas as pd
from scripts.v41_liquidity_tier import CFG, BASE, signals, allocate, summarize, ranks, BEGIN, END, CUT, OUT


def main():
    g = signals()
    observed_bp = g.slip*g.unit/(g["first"]+g.price)*10000
    tier = observed_bp.round().astype(int)
    np.testing.assert_allclose(observed_bp,tier,atol=1e-10,rtol=0)
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    results = []
    for label, pool in [("all",g),("roster",g[g.symbol.isin(roster)])]:
        for reduced in [False,True]:
            indices = pool.index[tier.loc[pool.index]==CFG.slip_small_bp] if reduced else ()
            normal,_ = allocate(pool,table,"h51",reduced_risk=indices)
            double,_ = allocate(pool,table,"h51",True,reduced_risk=indices)
            for period,start in [("full",BEGIN),("later",CUT)]:
                d = normal[normal.entry>=start]
                low = d[tier.loc[d.index]==CFG.slip_small_bp]
                results.append(dict(pool=label,reduced=reduced,period=period,
                                    low_n=len(low),low_usd=(low.r*low.risk).sum(),
                                    low_budget=low.risk.sum(),**summarize(normal,double,start)))
    out = pd.DataFrame(results)
    out.to_csv(OUT/"h68-risk-tier.csv",index=False)
    print(out[["pool","reduced","period","n","mean","lo","dd","stress_mean","weighted","usd","low_budget"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()

