"""H38. Inspect selected charts using only completed contract bars through the screenshot."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import pandas as pd
from scripts.v41_contraction import raw
from scripts.v41_cross import trial,CFG
from scripts.v41_h20_seed import BASE,INPUTS,SEED_AT,OUT,FOUR,inspect_frame,EarlyLoader,Loader,CUT,generate
from scripts.v41_h20_paper import RANKS,ranks,combine,reserve
from scripts.v41_replay_orders import Market,tradable

START = pd.Timestamp("2026-11-01",tz="UTC")
STOP = pd.Timestamp("2026-12-12 04:00",tz="UTC")
NAMES = [s+"USDT" for s in ("BIGTIME","EUL","MMT","RIVER","EVAA","CKB")]


def trace(part,s,load,offers,fills):
    m = Market(part,load)
    end = part.index[-1]+FOUR
    hits = []
    def execute(m,symbol,t,anchor):
        def block(ts):
            return m.block(m.bars.index.get_loc(ts))[:2]
        stamp = part.index[t]
        trade = trial(stamp,m.c[anchor],CFG.slippage_rate(m.qv[t]),block,True,end,report_open=True)
        if trade["reason"]=="unfilled":
            return None
        if stamp>=START:
            hits.append((stamp,trade["entry"]))
        return SimpleNamespace(exit=trade.get("exit",end))
    rows = [o for o in raw(m,s,execute) if o["placed"]>=START and o["shrink"]]
    if ([(o["placed"],o["limit"]) for o in rows]!=[(p[1],p[2]) for p in offers]
            or hits!=[(f["placed"],f["entry"]) for f in fills]):
        raise ValueError(f"anchor trace mismatch {s}")
    d = pd.DataFrame(rows)
    d["high"] = part.high.loc[d.placed].to_numpy()
    d["age_days"] = (d.placed-d.anchor_time)/pd.Timedelta(days=1)
    nearest = d.loc[(d.high/d.limit).idxmax()]
    recent = part.high.loc[START:]
    return dict(anchors=d.anchor_time.nunique(),first_anchor=d.anchor_time.min(),
                last_anchor=d.anchor_time.max(),youngest_days=d.age_days.min(),
                highest_at=recent.idxmax(),highest=recent.max(),closest_at=nearest.placed,
                closest_anchor=nearest.anchor_time,closest_limit=nearest.limit,
                closest_high=nearest.high,coverage=nearest.high/nearest.limit)


def collect(row):
    s = row.symbol
    full = pd.read_parquet(INPUTS/(s+".parquet"))
    if inspect_frame(full,SEED_AT)["sha256"]!=row.sha256:
        raise ValueError("seed drift")
    bars = full[full.index<STOP]
    inspect_frame(bars,STOP)
    early,late = EarlyLoader(s),Loader(s,STOP)
    def load(stamp):
        if stamp>=STOP:
            raise ValueError("post-screenshot read")
        return (early if stamp<CUT else late)(stamp)
    offers,fills = generate(s,bars,load,START,True)
    info = None
    if s in NAMES:
        part = list(tradable([bars]))[-1]
        m = Market(part,None)
        triggers = part.index[m.triggers]
        subset = triggers[triggers>=START]
        info = dict(symbol=s,first_2x=subset.min(),bars_2x=len(subset),parent_hits=len(fills),
                    first_plan=offers[0][1] if offers else None,**trace(part,s,load,offers,fills))
    return offers,fills,info


def main():
    roster = pd.read_csv(BASE/"seed.csv")
    if len(roster)!=521 or not set(NAMES)<=set(roster.symbol):
        raise ValueError("incomplete sample")
    plans,events,records = [],[],[]
    with ThreadPoolExecutor(4) as pool:
        for o,f,info in pool.map(collect,roster.itertuples()):
            plans.extend(o)
            events.extend(f)
            if info:
                records.append(info)
    d = combine(plans,events)
    closed,ids = reserve(d,table=ranks(RANKS,START,STOP),size_cap=True)
    orders = d.loc[ids]
    samples = []
    for record in records:
        s = record["symbol"]
        g = d[d.symbol==s]
        booked = orders[orders.symbol==s]
        record.update(plans=len(g),eligible_hits=g.entry.notna().sum(),reserved=len(booked),
                      entries=booked.entry.notna().sum(),closed=(closed.symbol==s).sum())
        for event in [e for e in events if e["symbol"]==s]:
            select = g[g.placed==event["placed"]]
            picked = booked[booked.placed==event["placed"]]
            fields = {k:event.get(k) for k in ("symbol","placed","anchor","peak","entry","first","second",
                                                 "be_time","exit","price","reason","r","unrealized")}
            samples.append(dict(**fields,shrink=len(select)>0,reserved=len(picked)>0))
    summary = pd.DataFrame(records).set_index("symbol").loc[NAMES].reset_index()
    detail = pd.DataFrame(samples,columns=["symbol","placed","anchor","peak","entry","first",
        "second","be_time","exit","price","reason","r","unrealized","shrink","reserved"])
    summary.to_csv(OUT/"h38-charts.csv",index=False)
    detail.to_csv(OUT/"h38-events.csv",index=False)
    print(summary.to_string(index=False))
    if len(detail):
        print(detail[["symbol","entry","reason","shrink","reserved"]].to_string(index=False))


if __name__=="__main__":
    main()
