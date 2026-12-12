"""E04: replay primary candidates, including unselected fills that start cooldown."""
from types import SimpleNamespace
import pandas as pd
import numpy as np
from scripts.v41_cross import trial, validate, CFG, FOUR, Loader, OUT
from scripts.v41_reserve import (offers, Market, HISTORY, segments, tradable, store,
                                read_run, reserve, allocate, describe, minute_dd,
                                START, END, measure, CACHE)


def replay(strict, reference):
    rows, orders, seen = [], [], set()
    def execute(m, symbol, t, anchor):
        def load(ts):
            i = m.bars.index.get_loc(ts)
            return m.block(i)[:2]
        row = trial(m.bars.index[t],m.c[anchor],CFG.slippage_rate(m.qv[t]),
                    load,strict,m.bars.index[-1]+FOUR)
        if row["reason"]=="unfilled":
            return None
        row.update(anchor=m.bars.index[anchor],symbol=symbol,placed=m.bars.index[t])
        if not strict:
            ref = reference[(symbol,row["placed"])]
            assert ref.anchor==row["anchor"]
            validate(ref,row)
        rows.append(row)
        return SimpleNamespace(**row)

    coverage = pd.read_csv(HISTORY/"coverage-history.csv")
    for i,r in enumerate(coverage[coverage.error.isna()].itertuples()):
        loader = Loader(r.symbol,None)
        n = 0
        for part in tradable(segments(store.CACHE_DIR/r.symbol/"4h.parquet",FOUR)):
            if len(part)>=86:
                n += len(part)
                orders.extend(offers(Market(part,loader),r.symbol,None,seen,execute))
        assert n==r.bars
        if i%200==199:
            print(strict,i+1,len(rows),flush=True)
    if not strict:
        assert seen==reference.keys()
    prefix = "strict" if strict else "control"
    trades = pd.DataFrame(rows)
    trades.to_parquet(CACHE/f"{prefix}-fills.parquet")
    pd.DataFrame(orders).to_parquet(CACHE/f"{prefix}-orders.parquet")
    print(prefix,len(rows),len(orders),flush=True)


def evaluate(prefix):
    trades = pd.read_parquet(CACHE/f"{prefix}-fills.parquet")
    orders = pd.read_parquet(CACHE/f"{prefix}-orders.parquet")
    d = orders.merge(trades,on=["symbol","placed"],how="left",validate="1:1")
    touched = d.dropna(subset=["entry"])
    a = allocate(touched,10)
    b,sent = reserve(d)
    rows = []
    for label,book,stress in [("touch",a,allocate(touched,10,True)),
                              ("reserve",b,reserve(d,True)[0])]:
        dd,floor = minute_dd(book,START,END)
        book["factor"] = book.balance/book.balance.shift(fill_value=10000.)
        mc = measure(book)["touch_25pct"] if len(book)>=100 and book.r.mean()>0 else np.nan
        rows.append(dict(model=prefix,allocation=label,primary=len(trades),orders=len(d),
                         candidates=len(touched),sent=len(sent) if label=="reserve" else None,
                         dd=dd,hit25=floor<=2500,mc25=mc,stress_mean=stress.net.mean(),
                         ret=book.balance.iloc[-1]/10000-1,**describe(book)))
        trades[label] = trades.set_index(["symbol","placed"]).index.isin(
            book.set_index(["symbol","placed"]).index)
    return rows,trades[["symbol","placed","entry","second","exit","reason","r","touch","reserve"]]


def report():
    original,o = evaluate("control")
    strict,s = evaluate("strict")
    summary = pd.DataFrame(original+strict)
    expected = pd.read_csv(OUT/"reserve-study.csv")
    keys = ["n","mean","lo","hi","dd","stress_mean","ret","mc25"]
    np.testing.assert_allclose(summary.iloc[:2][keys],expected.loc[~expected.outside,keys],
                               rtol=1e-9,atol=1e-12)
    diff = o.merge(s,on=["symbol","placed"],how="outer",suffixes=("_old","_new"),validate="1:1")
    changed = pd.Series(False,index=diff.index)
    for col in o.columns[2:]:
        left,right = diff[col+"_old"], diff[col+"_new"]
        changed |= ~(left.eq(right) | (left.isna() & right.isna()))
    diff[changed].to_csv(OUT/"cross-changes.csv",index=False)
    summary.to_csv(OUT/"cross-portfolio.csv",index=False)
    print(summary.iloc[:,:16].round(5).to_string(index=False))
    print("changed",changed.sum())


def main():
    raw = read_run("history")
    ref = {(t.symbol,t.entry.floor("4h")):t for t in
           raw[(raw.version=="primary") & raw.entry.notna()].itertuples()}
    assert len(ref)==750
    replay(False,ref)
    replay(True,ref)
    report()


if __name__=="__main__":
    main()
