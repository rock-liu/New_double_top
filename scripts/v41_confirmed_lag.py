"""H44. One full minute of latency from confirmation, including clock and cooldown effects."""
import sys
import pandas as pd
from scripts.v41_trigger import replay
from scripts.v41_peak_age import LAST
from scripts.v41_confirmed import audit,activate,attribution,score,ranks,BEGIN,END,OUT,CACHE


def main():
    d = pd.read_parquet(CACHE/"h44-market.parquet") if "--reuse" in sys.argv else replay(delay=1)
    pending = d[d.entry.notna() & d.exit.isna()]
    pending.reindex(columns=["symbol","placed","entry","anchor","unrealized"]).to_csv(
        OUT/"h44-open.csv",index=False)
    print("H44",len(d),"active",d.entry.count(),"open",len(pending),flush=True)
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    baseline = "h39"
    if len(pending):
        d = d[d.placed<LAST]
        old = pd.read_parquet(CACHE/"h27-market.parquet")
        baseline = "h44-control"
        score(activate(old[old.entry.notna() & (old.placed<LAST)]),table,baseline)
    cand = d[d.entry.notna()]
    active = activate(cand,delay=1)
    audit(cand,delay=1)
    book = score(active,table,"h44")
    attribution(book,"h44",baseline,by_decision=True)


if __name__=="__main__":
    main()
