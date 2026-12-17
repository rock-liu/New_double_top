"""H122. Apply a pinned lot grid as a counterfactual stress only."""
import json
from decimal import Decimal as D
from math import lcm
import pandas as pd
from scripts.v41_data_roster import LOCK, SEEDS, load_chain


def rules():
    saved = json.loads(LOCK.read_text())
    history = load_chain(sorted(pd.read_csv(SEEDS).symbol))
    grid, = [g for _,digest,g in history if digest==saved["grid"]]
    return grid.loc[saved["symbols"]].to_dict("index")


def align(rule, qty, price=None):
    keys = ["m_step","l_step","m_min","l_min","m_max","l_max","notional"]
    ms,ls,mm,lm,mx,lx,nom = values = [D(rule[k]) for k in keys]
    q = D(str(qty))
    if not all(x.is_finite() and x>0 for x in values) or not q.is_finite() or q<0:
        raise ValueError("invalid quantity or grid")
    if mm%ms or lm%ls or max(mm,lm)>min(mx,lx):
        raise ValueError("unsupported lot limits")
    scale = 10**max(0,-ms.as_tuple().exponent,-ls.as_tuple().exponent)
    step = D(lcm(int(ms*scale),int(ls*scale)))/scale
    out = min(q,mx,lx)//step*step
    if price is not None:
        p = D(str(price))
        if not p.is_finite() or p<=0:
            raise ValueError("invalid price")
        if out*p<nom:
            return 0.
    return float(out) if out>=max(mm,lm) else 0.
