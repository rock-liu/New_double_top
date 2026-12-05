"""Matched entry study conditional on completed V3.7 baseline trades."""
import numpy as np
import pandas as pd
from scripts.v37_local import OUT, CACHE, STEP, simulate_exit


def compare(t, tape, funding):
    start=t.entry_time
    tape=tape.loc[start:]
    gaps=np.flatnonzero(tape.index.to_series().diff().iloc[1:].ne(STEP))
    if len(gaps):
        tape=tape.iloc[:gaps[0]+1]
    stamps=tape.index
    o,h,l,c=(tape[k].to_numpy() for k in ("open","high","low","close"))
    assert stamps[0]==start and o[0]==t.entry
    result=simulate_exit(o,h,l,stamps,funding,0,t.stop,t.tp1,t.tp2)
    assert result and np.isclose(result[-1],t.net_r) and stamps[result[0]]==t.exit_time
    for i in range(min(96,len(o))):
        if h[i]>=t.stop or l[i]<=t.tp1 or c[i]>1.03*t.peak:
            return dict(status="invalidated",b_r=0.)
        if h[i]>=.98*t.peak and c[i]<.98*t.peak:
            j=i+1
            if j==len(o):
                break
            if not t.tp1<o[j]<t.stop:
                return dict(status="invalid_open",b_r=0.)
            result=simulate_exit(o,h,l,stamps,funding,j,t.stop,t.tp1,t.tp2)
            if result is None:
                return dict(status="censored_position",b_entry=stamps[j])
            s,first,price,reason,net=result
            return dict(status="filled",b_entry=stamps[j],b_price=o[j],b_exit=stamps[s],b_reason=reason,b_r=net)
    if len(o)>=96 and not (i==95 and h[i]>=.98*t.peak and c[i]<.98*t.peak):
        return dict(status="expired",b_r=0.)
    return dict(status="censored_window")


def main():
    pool=pd.read_csv(OUT/"v37_proxy.csv",parse_dates=["entry_time","exit_time"],float_precision="round_trip")
    rows=[]
    for symbol,part in pool.groupby("symbol"):
        folder=CACHE/symbol
        tape=pd.read_parquet(folder/"15m.parquet").set_index("ts").sort_index()
        end=pd.Timestamp("2026-10-31",tz="UTC")
        tape=tape[tape.index<end]
        file=folder/"funding.parquet"
        f=pd.read_parquet(file).rate if file.exists() else pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
        for t in part.itertuples():
            rows.append(dict(symbol=symbol,entry_time=t.entry_time,a_r=t.net_r,**compare(t,tape,f)))
    d=pd.DataFrame(rows).sort_values(["entry_time","symbol"])
    d["delta"]=d.b_r-d.a_r
    d.to_csv(OUT/"entry_pairs.csv",index=False)
    print(d.groupby("status").agg(n=("a_r","size"),a=("a_r","sum"),b=("b_r","sum")))
    known=d.dropna(subset=["b_r"])
    for label,g in known.groupby(known.status=="filled"):
        print("filled",label,g.groupby(g.a_r>0).agg(n=("a_r","size"),a=("a_r","sum"),b=("b_r","sum")))
    print("B wins",sum(known.b_r>0),"delta",known.delta.sum())
    monthly=known.groupby(known.entry_time.dt.strftime("%Y-%m")).delta.agg(["sum","size"]).reindex(pd.period_range("2022-11","2026-10",freq="M").astype(str),fill_value=0).to_numpy()
    boot=monthly[np.random.default_rng(42).integers(0,len(monthly),(10000,len(monthly)))].sum(axis=1)
    print("paired CI",np.quantile(boot[:,0]/boot[:,1],[.025,.975]))


if __name__=="__main__":
    main()
