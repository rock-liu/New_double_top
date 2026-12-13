"""H33. Ex-post roster selection bias. The resulting book is not tradable."""
import pandas as pd
from scripts.v41_market_capacity import load_book
from scripts.v41_liquidity_stress import ledger,metrics,BEGIN,END,CUT,OUT,CACHE
from scripts.v41_h20_paper import BASE
from scripts.v41_h20 import ranks
from scripts.v41_reserve import reserve

KEY = ["symbol","entry"]


def attribution(d,arm):
    d = d.copy()
    d["net"] = d.r
    d["affected"] = True
    rows = []
    for period,start in [("full",BEGIN),("later",CUT)]:
        g = d[d.entry>=start]
        if len(g)<2:
            raise ValueError("insufficient observations")
        stats = metrics(g,start)
        stats.pop("affected")
        rows.append(dict(group=arm,period=period,**stats))
    return rows


def run(label,book,path,roster):
    inside = book.symbol.isin(roster)
    rows = []
    for name,g in [("original",book),("present",book[inside]),("absent",book[~inside])]:
        rows.extend(attribution(g,name))
    data = pd.read_parquet(CACHE/path)
    data = data[data.symbol.isin(roster)]
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    actual,sent = reserve(data,table=table,size_cap=True)
    stressed,_ = reserve(data,True,table,size_cap=True)
    if not set(actual.symbol)<=roster:
        raise ValueError("unexpected symbol")
    extra = attribution(actual,"reallocated")
    extra[0].update(sent=len(sent),replayed_double=stressed.net.mean(),
                    replayed_double_ret=stressed.balance.iloc[-1]/10000-1)
    rows.extend(extra)
    prior = set(map(tuple,book.loc[inside,KEY].values))
    after = set(map(tuple,actual[KEY].values))
    print(label,"removed",sum(~inside),"reassigned in",len(after-prior),"out",len(prior-after),flush=True)
    return pd.DataFrame(rows).assign(arm=label)


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    if len(roster)!=521:
        raise ValueError("roster size")
    results = pd.concat([run("H20",ledger(),"strict-standing.parquet",roster),
                         run("H27",load_book(),"h27-market.parquet",roster)])
    results.to_csv(OUT/"h33-roster.csv",index=False)
    print(results[["arm","period","group","n","mean","lo","hi","dd","mc25"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()
