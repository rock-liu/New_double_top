"""H79. Attribute the early-to-late expectancy shift in the stressed book."""
import numpy as np
import pandas as pd
from scripts.v41_wait_size_feedback import scenario, sized_signals, ranks, BASE, OUT, BEGIN, CUT, END


def describe(d):
    winners = d.net>0
    return dict(n=len(d),net=d.net.mean(),win=winners.mean(),
                winner=d.net[winners].mean(),loser=d.net[~winners].mean(),
                target=d.reason.eq("tp_market").mean(),stop=d.reason.eq("stop").mean(),
                funding=d.funding.mean(),fees=d.fee.mean(),slip=d.slip.mean(),
                base_gross=((d["first"]-d.price)/d.unit).mean(),
                execution_delta=(d.net+d.fee+d.slip-d.funding-(d["first"]-d.price)/d.unit).mean())


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    g = sized_signals()
    g = g[g.symbol.isin(roster)].reset_index(drop=True)
    for k in ("fee","funding","slip"):
        g[k] *= .06*g.peak/g.unit
    caps = pd.read_csv(OUT/"h75-market-capacity.csv",parse_dates=["entry","stamp"])
    book,_,_ = scenario(g,ranks(OUT/"historical-ranks.csv",BEGIN,END),
                        caps.set_index(["symbol","entry"]).sort_index(),False)
    early, late = describe(book[book.entry<CUT]), describe(book[book.entry>=CUT])
    rows = pd.DataFrame([dict(period="early",**early),dict(period="later",**late)])
    p = (late["win"]+early["win"])/2
    attribution = dict(win_frequency=(late["win"]-early["win"])*(
                     (early["winner"]+late["winner"]-early["loser"]-late["loser"])/2),
                     winner_size=p*(late["winner"]-early["winner"]),
                     loser_size=(1-p)*(late["loser"]-early["loser"]))
    np.testing.assert_allclose(sum(attribution.values()),late["net"]-early["net"],atol=1e-12)
    rows.to_csv(OUT/"h79-periods.csv",index=False)
    pd.DataFrame([attribution]).to_csv(OUT/"h79-attribution.csv",index=False)
    print(rows.round(5).to_string(index=False))
    print(attribution)


if __name__ == "__main__":
    main()

