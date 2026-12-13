"""H03. Separate pre-window test of the frozen strategy."""
from concurrent.futures import ThreadPoolExecutor
import sys
import pandas as pd
from scripts.v41_history import EARLY, OUT, keys, symbol_bars, tradable, Market, FOUR
from scripts.v41_early_minutes import EarlyLoader
from scripts.v41_forward import PLANS, shrink
from scripts.v41_daily_gaps import restore
from scripts.v41_reserve import reserve, universe, describe, minute_dd, measure

BEGIN = pd.Timestamp("2020-01-01",tz="UTC")
END = pd.Timestamp("2022-11-01",tz="UTC")


def replay(item):
    sym,months,patches = item
    loader = EarlyLoader(sym)
    events = []
    digest = error = None
    try:
        d,digest = symbol_bars(sym,months)
        if patches:
            d = restore(sym,d,patches)
        for part in tradable([d]):
            if len(part)<86:
                continue
            for r in Market(part,loader).run(PLANS["primary"]):
                if "entry" not in r:
                    continue
                stamp = r["entry"]
                if r["reason"]=="open":
                    i = part.index.get_loc(stamp.floor("4h"))
                    r.update(exit=part.index[-1]+FOUR,r=0.,stress=0.,
                             priority=part.close.iloc[i-1]/part.close.iloc[i-7]-1)
                events.append(dict(r,symbol=sym,placed=stamp,shrunk=shrink(part,stamp)))
    except Exception as exc:
        error = str(exc)[:220]
        print(sym,error,flush=True)
    return dict(symbol=sym,digest=digest,error=error,blocks=loader.blocks,
                api_months=" ".join(loader.fallback),
                execution_digest=loader.sources.hexdigest() if loader.blocks else "",
                inactive=loader.inactive,settlements=loader.settlements,primary=len(events)),events


def main():
    groups = {}
    for sym,month in keys():
        groups.setdefault(sym,[]).append(month)
    preview = "--preload" in sys.argv
    if preview:
        groups = {s:m for s,m in groups.items() if all((EARLY/f"{s}-{t}.sha").exists() for t in m)}
        if (EARLY/"execution-check.csv").exists():
            prior = pd.read_csv(EARLY/"execution-check.csv")
            done = set(prior.loc[prior.error.isna(),"symbol"])
            groups = {s:m for s,m in groups.items() if s not in done}
    prefix = "early"
    patches = {}
    if "--daily" in sys.argv:
        prefix = "restored"
        audit = pd.read_csv(OUT/"early-gaps.csv")
        if audit.duplicated(["symbol","day"]).any() or audit.missing.sum()!=1638:
            raise ValueError("unexpected daily audit")
        patches = {s:list(g.itertuples()) for s,g in audit.groupby("symbol")}
    print("symbols",len(groups),flush=True)
    results = {}
    for workers in (5,3,1):
        pending = [(s,m,patches.get(s)) for s,m in groups.items() if s not in results or
                   (results[s][0]["error"] or "").startswith("GET failed:")]
        if not pending:
            break
        with ThreadPoolExecutor(workers) as pool:
            for i,(record,result) in enumerate(pool.map(replay,pending),1):
                results[record["symbol"]] = record,result
                if i%20==0:
                    print(i,len(pending),flush=True)
    coverage = pd.DataFrame([results[s][0] for s in groups])
    if preview:
        return
    coverage.to_csv(EARLY/"execution-check.csv",index=False)
    if coverage.error.notna().any():
        raise ValueError("incomplete replay")
    ref = pd.read_csv(OUT/"history-coverage.csv").set_index("symbol")
    if not coverage.set_index("symbol").digest.equals(ref.archive_digest):
        raise ValueError("different 4H sources")
    coverage.drop(columns=["digest","error"]).to_csv(OUT/f"{prefix}-execution.csv",index=False)
    report(pd.DataFrame([r for s in groups for r in results[s][1]]),prefix)


def report(events,prefix):
    table = universe.top_mcap_by_quarter(universe.load_mcap_table(OUT/"early-top20.csv"))
    if len(table)!=12 or any(len(v)!=20 for v in table.values()):
        raise ValueError("incomplete early ranks")
    g = events[events.shrunk].copy()
    book,_ = reserve(g,table=table)
    stress,_ = reserve(g,True,table)
    events["selected"] = events.index.isin(book.index)
    events.drop(columns=["path"]).to_csv(OUT/f"{prefix}-signals.csv",index=False)
    closed = book[book.reason!="open"].copy()
    print("primary,shrunk,selected,closed",len(events),len(g),len(book),len(closed))
    results = []
    for period in ["full",2020,2021,2022]:
        sub = closed if period=="full" else closed[closed.entry.dt.year==period]
        results.append(dict(period=period,**describe(sub)))
    if len(closed):
        dd,floor = minute_dd(closed,BEGIN,END)
        results[0].update(dd_closed=dd,min_equity_closed=floor,
                          stress_mean=stress.loc[stress.reason!="open","net"].mean(),
                          ret_closed=closed.balance.iloc[-1]/10000-1)
        if len(closed)>=100 and closed.net.mean()>0 and len(closed)==len(book):
            closed["factor"] = closed.balance/closed.balance.shift(fill_value=10000.)
            months = pd.date_range(BEGIN,END,inclusive="left",freq="MS").strftime("%Y-%m").tolist()
            if closed.exit.max()==END:
                months.append(END.strftime("%Y-%m"))
            results[0]["mc25"] = measure(closed,months=months)["touch_25pct"]
    summary = pd.DataFrame(results)
    summary.to_csv(OUT/f"{prefix}-results.csv",index=False)
    print(summary.iloc[:,:7].round(5).to_string(index=False))


if __name__=="__main__":
    main()
