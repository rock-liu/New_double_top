"""H123. Attribute grid sensitivity to membership versus shared trades."""
import numpy as np
import pandas as pd
from scripts.v41_partial import main as replay, OUT


def main():
    before,after = [replay(True,lot,True) for lot in (False,True)]
    totals,details = [],[]
    for (double,adverse),a in before.items():
        b = after[double,adverse]
        for d,file in [(a,"h121-price-floor.csv"),(b,"h122-lot.csv")]:
            d["usd"] = d.risk*d.net
            if not d.index.is_unique:
                raise ValueError("duplicate entry")
            saved = pd.read_csv(OUT/file)
            row = saved[(saved.double==double)&(saved.adverse==adverse)&(saved.period=="full")].iloc[0]
            np.testing.assert_allclose([len(d),d.usd.sum(),d.net.mean()],[row.n,row.usd,row["mean"]],rtol=1e-11)
        common = a.index.intersection(b.index)
        removed,added = a.index.difference(b.index),b.index.difference(a.index)
        shared = b.loc[common,"usd"].sum()-a.loc[common,"usd"].sum()
        old,new = a.loc[removed,"usd"].sum(),b.loc[added,"usd"].sum()
        delta = b.usd.sum()-a.usd.sum()
        np.testing.assert_allclose(delta,shared-old+new,atol=1e-9)
        totals.append(dict(double=double,adverse=adverse,common=len(common),removed=len(removed),
                           added=len(added),shared_delta=shared,removed_usd=old,added_usd=new,
                           delta=delta,shared_mean_after=b.loc[common,"net"].mean()))
        for d,idx,tag in [(a,removed,"removed"),(b,added,"added")]:
            details.append(d.loc[idx,["risk","net","usd"]].reset_index().assign(
                double=double,adverse=adverse,change=tag))
    result = pd.DataFrame(totals)
    result.to_csv(OUT/"h123-membership.csv",index=False)
    pd.concat(details).to_csv(OUT/"h123-switches.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
