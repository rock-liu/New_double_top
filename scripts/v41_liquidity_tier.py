"""H67. Exclude the existing lowest turnover tier before allocating risk."""
import numpy as np
import pandas as pd
from dtbacktest.v4 import CFG
from scripts.v41_cohort import signals, allocate, summarize, ranks, BEGIN, CUT, END, OUT
from scripts.v41_h51_paper import BASE


def main():
    g = signals()
    # Invert original modeled cost to recover its already-known prior-volume tier.
    bp = g.slip*g.unit/(g["first"]+g.price)*10000
    tier = bp.round().astype(int)
    np.testing.assert_allclose(bp,tier,atol=1e-10,rtol=0)
    if not set(tier).issubset({CFG.slip_small_bp, CFG.slip_mid_bp, CFG.slip_large_bp}):
        raise ValueError("unrecognized cost tier")
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    rows = []
    for name, pool in [("all",g),("roster",g[g.symbol.isin(roster)])]:
        for filtered in [False,True]:
            d = pool[tier.loc[pool.index]!=CFG.slip_small_bp] if filtered else pool
            a,_ = allocate(d,table,"h51")
            b,_ = allocate(d,table,"h51",True)
            for period,start in [("full",BEGIN),("later",CUT)]:
                rows.append(dict(pool=name,filtered=filtered,period=period,offers=len(d),
                                 **summarize(a,b,start)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT/"h67-liquidity-tier.csv",index=False)
    print(out[["pool","filtered","period","n","mean","lo","dd","stress_mean","mc25"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()

