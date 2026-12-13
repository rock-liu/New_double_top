"""H35. Exit versus mark-to-market equity, keeping cross-month floating PnL."""
import numpy as np
import pandas as pd
from scripts.v41_liquidity_stress import ledger,BEGIN,END,OUT
from scripts.v41_market_capacity import load_book,MIN
from scripts.v41_continuous import measure

MONTHS = pd.date_range(BEGIN,END,freq="MS")


def equity(book,start,end):
    n = int((end-start)/MIN)
    changes = np.zeros(n+1)
    for t in book.itertuples():
        i = int((t.entry-start)/MIN)
        j = int((t.exit-start)/MIN)
        if not 0<=i<j<=n or j-i!=len(t.path)+1:
            raise ValueError("cash flow clock")
        changes[i+1:j+1] += np.diff(np.r_[0.,t.path.astype(float),t.r])*t.risk
    eq = 10000+changes.cumsum()
    np.testing.assert_allclose(eq[-1],book.balance.iloc[-1],rtol=1e-11)
    if not np.isfinite(eq).all() or eq.min()<=0:
        raise ValueError("invalid equity")
    return eq


def block(eq):
    p = np.log(eq/eq[0])
    return p[-1],p.max(),p.min(),(np.maximum.accumulate(p)-p).max()


def simulate(blocks,span):
    n = len(blocks)
    rng = np.random.default_rng(42)
    offsets = rng.integers(0,n,(10000,(n+span-1)//span))
    ids = ((offsets[:,:,None]+np.arange(span))%n).reshape(10000,-1)[:,:n]
    level = np.zeros(10000)
    floor,peak,dd = level.copy(),level.copy(),level.copy()
    for idx in ids.T:
        end,hi,lo,inside = blocks[idx].T
        floor = np.minimum(floor,level+lo)
        dd = np.maximum.reduce([dd,inside,peak-level-lo])
        peak = np.maximum(peak,level+hi)
        level += end
    draws = -np.expm1(-dd)
    return dict(p05_return=np.expm1(np.quantile(level,.05)),med_dd=np.median(draws),
                p95_dd=np.quantile(draws,.95),p99_dd=np.quantile(draws,.99),worst_dd=draws.max(),
                dd25=(draws>.25).mean(),mc25=(floor<=np.log(.25)).mean())


def compare(book,label):
    eq = equity(book,BEGIN,END)
    dd = 1-eq/np.maximum.accumulate(eq)
    worst = int(np.argmax(dd))
    original = pd.read_csv(OUT/(label.lower()+"-results.csv")).iloc[0]
    np.testing.assert_allclose([eq[-1]/10000-1,dd[worst]],[original.ret,original.dd],rtol=1e-10)
    printed = book.copy()
    printed["factor"] = printed.balance/printed.balance.shift(fill_value=10000.)
    ref = measure(printed,months=MONTHS.strftime("%Y-%m"))
    cash,mtm = [],[]
    prior = 10000.
    for start in MONTHS:
        end = min(start+pd.offsets.MonthBegin(1),END)
        values = book.balance[(book.exit>=start)&(book.exit<end)]
        realized = np.r_[prior,values]
        cash.append(block(realized))
        prior = realized[-1]
        # Equity at the month boundary contains the previous month's final minute.
        mtm.append(block(eq[int((start-BEGIN)/MIN):int((end-BEGIN)/MIN)+1]))
    rows = []
    for kind,blocks,span in [("exit",cash,1),("mtm",mtm,1),("mtm",mtm,3)]:
        a = np.asarray(blocks)
        np.testing.assert_allclose(np.exp(a[:,0].sum()),eq[-1]/10000,rtol=1e-11)
        stats = simulate(a,span)
        if kind=="exit":
            np.testing.assert_allclose([stats["p95_dd"],stats["mc25"]],
                                       [ref["dd_p95"],ref["touch_25pct"]],atol=1e-12)
        rows.append(dict(arm=label,source=kind,span=span,n=len(book),mean=book.r.mean(),
                         lo=original.lo,hi=original.hi,actual_dd=ref["dd"] if kind=="exit" else dd[worst],
                         **stats))
    return rows


def main():
    result = pd.DataFrame(compare(ledger(),"H20")+compare(load_book(),"H27"))
    result.to_csv(OUT/"h35-mtm.csv",index=False)
    print(result.round(6).to_string(index=False))


if __name__=="__main__":
    main()
