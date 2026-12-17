"""H117. Compare every decision-window cutoff with H98 after settlement repricing."""
import numpy as np
import pandas as pd
from scripts.v41_joint_book import portfolio, FOUR
from scripts.v41_hour_capacity import inputs, scenario, OUT


def main():
    g, table, caps, joint = inputs()
    summary = []
    for double in (False,True):
        ref,_,_ = scenario(g,table,caps,double,**joint)
        data = g.copy()
        data.loc[ref.index,"stress" if double else "r"] = ref.net
        rows = list(data.sort_values("entry").itertuples())
        cuts = sorted(set(g.entry.dt.floor("4h")+FOUR)|{g.exit.max().ceil("4h")})
        peak = checks = 0
        for end in cuts:
            subset = [r if r.exit<=end else r._replace(exit=pd.NaT,r=np.nan,stress=np.nan)
                      for r in rows if r.entry<end]
            book = portfolio(subset,table,end,double)
            expected = ref[ref.entry<end]
            closed = expected[expected.exit<=end]
            opened = expected[expected.exit>end]
            for field, frame in [("entries",expected),("settled",closed),("opened",opened)]:
                a = {(x["symbol"],x["entry"]):x["risk"] for x in book[field]}
                b = {(t.symbol,str(t.entry)):t.risk for t in frame.itertuples()}
                if a.keys()!=b.keys():
                    raise ValueError((double,end,field,a.keys()^b.keys()))
                np.testing.assert_allclose(list(a.values()),[b[k] for k in a],rtol=0,atol=1e-10)
            np.testing.assert_allclose([x["balance"] for x in book["settled"]],closed.balance,
                                       rtol=0,atol=1e-9)
            np.testing.assert_allclose(book["reserved"],opened.risk.sum(),rtol=0,atol=1e-10)
            peak = max(peak,len(opened))
            checks += len(opened)
        summary.append(dict(double=double,candidates=len(rows),windows=len(cuts),trades=len(ref),
                            open_checks=checks,peak_open_at_cut=peak,balance=book["balance"]))
    result = pd.DataFrame(summary)
    print(result.to_string(index=False))
    result.to_csv(OUT/"h117-joint-book.csv",index=False)


if __name__=="__main__":
    main()
