"""H51. Size from the completed trigger only, in units fixed before the delayed sale."""
import numpy as np
import pandas as pd
from scripts.v41_confirmed import activate,audit,score,MIN,CACHE,OUT,BEGIN,END,ranks
from scripts.v41_confirmed_size import capacity
from scripts.v41_delayed_risk import exposure
from scripts.v41_market_capacity import costs,inspect
from scripts.v41_price_stress import main as price_stress
from scripts.v41_contraction import LAST


def budget(peak,previous_cap,close,sell):
    if (not np.isfinite([peak,previous_cap,close,sell]).all() or min(peak,previous_cap,close)<=0
            or sell<0 or close>=1.01*peak):
        raise ValueError("invalid decision inputs")
    unit = max(.06*peak,1.01*peak-close)
    cap = min(previous_cap/(.06*peak),.05*sell)*unit
    return unit,cap


def scale(active,x):
    if (not active.index.equals(x.index) or active.symbol.ne(x.symbol).any()
            or active.entry.ne(x.entry).any() or active.placed.ne(x.observed+MIN).any()):
        raise ValueError("misaligned trigger limits")
    a = active.copy()
    units,caps = zip(*(budget(*row) for row in zip(a.peak,a.cap,x.confirm_close,x.sell_volume)))
    a["unit"] = units
    a["cap"] = caps
    factor = .06*a.peak/a.unit
    np.testing.assert_allclose(a.cap*factor,x.cap,atol=1e-10,rtol=1e-12)
    for field in ["r","stress","fee","funding","slip","mae","mfe"]:
        a[field] = a[field]*factor
    a["path"] = [p.astype(float)*k for p,k in zip(a.path,factor)]
    np.testing.assert_allclose((a["first"]-a.price)/a.unit+a.funding-a.fee-a.slip,a.r,atol=1e-11)
    np.testing.assert_allclose(a.r-a.slip,a.stress,atol=1e-11)
    return a[a.cap>0]


def main():
    stream = pd.read_parquet(CACHE/"h48-market.parquet")
    cand = stream[stream.entry.notna()]
    if cand.exit.isna().any() or len(cand)!=511:
        raise ValueError("censored H48 history")
    audit(cand,delay=1)
    x = capacity(cand,1,"h51")
    d = scale(activate(cand,1),x)
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    print("confirmed",len(cand),"used",len(d),"larger distance",(d.unit>.06*d.peak).sum(),flush=True)
    risks = []
    for name,panel in [("h51-common",d[d.window<LAST]),("h51",d)]:
        book = score(panel,table,name).reset_index(drop=True)
        risks.append(dict(arm=name,**exposure(book)))
        book[["symbol","placed","entry","unit","cap","risk","first","price","fee","funding",
              "slip","r","stress"]].to_csv(OUT/f"{name}-units.csv",index=False)
    risk = pd.DataFrame(risks)
    risk.to_csv(OUT/"h51-risk.csv",index=False)
    print(risk.to_string(index=False),flush=True)
    costs(book,"h51")
    inspect(book,"h51")
    price_stress(book,"h51")


if __name__=="__main__":
    main()
