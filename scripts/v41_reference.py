"""H48. Change only exit reference levels in the H44 delayed execution arm."""
import sys
import pandas as pd
from scripts.v41_trigger import replay
from scripts.v41_peak_age import LAST
from scripts.v41_confirmed import audit,activate,attribution,score,ranks,BEGIN,END,OUT,CACHE
from scripts.v41_market_capacity import load_book


def main():
    d = pd.read_parquet(CACHE/"h48-market.parquet") if "--reuse" in sys.argv else replay(delay=1,fixed=True)
    pending = d[d.entry.notna() & d.exit.isna()]
    pending.reindex(columns=["symbol","placed","entry","anchor","unrealized"]).to_csv(
        OUT/"h48-open.csv",index=False)
    print("H48",len(d),"active",d.entry.count(),"open",len(pending),flush=True)
    cand = d[d.entry.notna() & (d.placed<LAST)]
    active = activate(cand,delay=1)
    audit(cand,delay=1)
    base = pd.read_csv(OUT/"h44-book.csv",parse_dates=["placed"])
    if base.placed.max()>=LAST:
        raise ValueError("inconsistent controls")
    book = score(active,ranks(OUT/"historical-ranks.csv",BEGIN,END),"h48")
    load_book("h48","h48")
    attribution(book,"h48","h44",by_decision=True)


if __name__=="__main__":
    main()
