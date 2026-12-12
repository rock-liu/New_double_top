"""Minute replay of all historical setups, or fixed-date active market snapshots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import pandas as pd
from dtbacktest.v4 import Market, PLANS, FOUR, MIN
from dtbacktest import universe,store
from scripts.v4_data import CACHE,OUT,minute,funding,public,recent
from scripts.version_audit import segments


def rate_api(sym,begin,end):
    rows = public("fundingRate",symbol=sym,startTime=begin.value//10**6,
                  endTime=end.value//10**6-1,limit=1000)
    if len(rows)>=1000:
        raise ValueError("funding pagination needed")
    return {pd.Timestamp(r["fundingTime"],unit="ms",tz="UTC").floor("min"):
            float(r["fundingRate"]) for r in rows}


class Loader:
    def __init__(self,sym,cutoff):
        self.sym,self.cutoff = sym,cutoff
        self.months = {}
        self.rates = {}
        self.blocks = 0
        self.fallback = set()

    def __call__(self,stamp):
        sym = self.sym
        month = stamp.strftime("%Y-%m")
        end = stamp+FOUR
        first = stamp.normalize().replace(day=1)
        until = first+pd.offsets.MonthBegin(1)
        if month not in self.months:
            live = self.cutoff is not None and until>self.cutoff
            try:
                self.months[month] = None if live else minute(sym,month)
            except Exception:
                if self.cutoff is None:
                    raise
                # Monthly archive publication may lag the first paper run.
                self.months[month] = None
            try:
                rates = {} if live else funding(sym,month)
            except Exception:
                rates = {}
            if not rates:
                self.fallback.add(month)
                stop = min(until,self.cutoff) if self.cutoff is not None else until
                file = CACHE/f"{sym}-{int(stop.timestamp())}-fund.json"
                if not file.exists():
                    r = rate_api(sym,first,stop)
                    file.write_text(json.dumps({str(k):v for k,v in r.items()}))
                rates = {pd.Timestamp(k):v for k,v in json.loads(file.read_text()).items()}
            if not rates:
                raise ValueError(f"no funding {month}")
            self.rates[month] = rates
        data = self.months[month]
        if data is None:
            path = CACHE/f"{sym}-{int(end.timestamp())}-minute.parquet"
            if not path.exists():
                recent(sym,"1m",end,240).to_parquet(path)
            data = pd.read_parquet(path)
        part = data.loc[stamp:end-MIN]
        if not part.index.equals(pd.date_range(stamp,periods=240,freq=MIN).as_unit(part.index.unit)):
            raise ValueError(f"minute gap {stamp}")
        self.blocks += 1
        rates = self.rates[month]
        return part[["open","high","low","close"]].to_numpy(),{i:rates.get(stamp+i*MIN,0.) for i in (0,60,120,180)}


def blocks(folder,sym):
    path = folder/(sym+".parquet")
    if not path.exists():
        raise ValueError("snapshot missing")
    data = pd.read_parquet(path)
    for _,part in data.groupby(data.index.to_series().diff().ne(FOUR).cumsum()):
        yield part


def tradable(parts):
    for bars in parts:
        valid = bars[bars.quote_volume>0]
        for _,part in valid.groupby(valid.index.to_series().diff().ne(FOUR).cumsum()):
            yield part


def replay(snapshot=None, resume=False):
    folder = CACHE/("snapshot-"+snapshot) if snapshot else None
    cutoff = pd.to_datetime(snapshot,format="%Y%m%d%H",utc=True) if snapshot else None
    dest = CACHE/("audit-"+(snapshot or "history"))
    dest.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    syms = (json.loads((folder/"universe.json").read_text()) if folder else
            universe.select_universe([p.parent.name for p in store.CACHE_DIR.glob("*/4h.parquet")]))
    def worker(sym):
        path = dest/(sym+".parquet")
        meta = dest/(sym+".json")
        if resume and meta.exists() and path.exists():
            return json.loads(meta.read_text())
        res = []
        loader = Loader(sym,cutoff)
        n = 0
        try:
            parts = blocks(folder,sym) if folder else segments(store.CACHE_DIR/sym/"4h.parquet", FOUR)
            for bars in tradable(parts):
                if len(bars)<86:
                    continue
                n += len(bars)
                market = Market(bars,loader)
                if not len(market.triggers):
                    continue
                for label,plan in PLANS.items():
                    for row in market.run(plan):
                        res.append(dict(row,symbol=sym,version=label))
            pd.DataFrame(res).to_parquet(path)
            info = dict(symbol=sym,bars=n,blocks=loader.blocks,rows=len(res),fallback=len(loader.fallback),error="")
            meta.write_text(json.dumps(info))
            return info
        except Exception as exc:
            print(sym,repr(exc)[:200],flush=True)
            return dict(symbol=sym,bars=n,blocks=loader.blocks,rows=0,error=str(exc)[:200])
    with ThreadPoolExecutor(5) as pool:
        stats = []
        for i,info in enumerate(pool.map(worker,syms),1):
            stats.append(info)
            if i%100==0:
                print(i,len(syms),flush=True)
    coverage = pd.DataFrame(stats)
    coverage.to_csv(OUT/("coverage-"+(snapshot or "history")+".csv"),index=False)
    print(coverage[["bars","blocks","rows"]].sum(), "errors",coverage.error.ne("").sum())


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot")
    parser.add_argument("--resume",action="store_true")
    replay(**vars(parser.parse_args()))
