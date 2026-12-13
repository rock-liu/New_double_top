"""H03. Verify early execution inputs independently of the 4H cache."""
from hashlib import sha256
from io import BytesIO
from urllib.parse import quote
from urllib.error import HTTPError
import json
import numpy as np
import pandas as pd
from scripts.v41_archives import CACHE, store
from dtbacktest.v4 import MIN, FOUR
from scripts.v4_data import public

RAW = CACHE/"early-exec"


def verified(url):
    RAW.mkdir(parents=True,exist_ok=True)
    path = RAW/url.split("/")[-1]
    check = path.with_suffix(".sha")
    if path.exists() and check.exists():
        data = path.read_bytes()
        if sha256(data).hexdigest()==check.read_text():
            return data
    expected = store._get(url+".CHECKSUM",retries=3,timeout=15).decode().split()[0]
    data = store._get(url,retries=3,timeout=35)
    if sha256(data).hexdigest()!=expected:
        raise ValueError("checksum "+path.name)
    path.write_bytes(data)
    check.write_text(expected)
    return data


def minutes(sym,month):
    data = verified(quote(store.month_url(sym,month,"1m"),safe=":/"))
    raw = store._parse_zip(data)
    idx = pd.DatetimeIndex(pd.to_datetime(raw.open_time,unit="ms",utc=True))
    if (not idx.is_unique or not idx.is_monotonic_increasing or
            not idx.floor("min").equals(idx) or not (raw.close_time-raw.open_time==59999).all()):
        raise ValueError("minute timestamps "+month)
    d = raw[store.OUT_COLS].astype(float)
    d.index = idx
    return d


def rates(sym,month):
    url = (f"{store.S3_HOST}/{store.S3_BUCKET}/data/futures/um/monthly/fundingRate/"
           f"{sym}/{sym}-fundingRate-{month}.zip")
    path = RAW/f"{sym}-{month}-api.json"
    df = None
    if not path.exists():
        try:
            df = pd.read_csv(BytesIO(verified(quote(url,safe=":/"))),compression="zip")
        except HTTPError as exc:
            if exc.code!=404:
                raise
    if df is None:
        begin = pd.Timestamp(month+"-01",tz="UTC")
        end = begin+pd.offsets.MonthBegin(1)
        rows = (json.loads(path.read_text()) if path.exists() else
                public("fundingRate",symbol=sym,startTime=begin.value//10**6,
                       endTime=end.value//10**6-1,limit=1000))
        if not 0<len(rows)<1000 or any(r["symbol"]!=sym for r in rows):
            raise ValueError(f"invalid rate history {sym} {month}")
        df = pd.DataFrame(dict(calc_time=[r["fundingTime"] for r in rows],
                               last_funding_rate=[float(r["fundingRate"]) for r in rows]))
        if not path.exists():
            path.write_text(json.dumps(rows))
    ts = pd.to_datetime(df.calc_time,unit="ms",utc=True).dt.floor("min")
    if (ts.duplicated().any() or not np.isfinite(df.last_funding_rate).all()
            or not ts.dt.strftime("%Y-%m").eq(month).all()):
        raise ValueError("funding data "+month)
    return dict(zip(ts,df.last_funding_rate))


class EarlyLoader:
    def __init__(self,sym):
        self.sym = sym
        self.month = None
        self.blocks = self.inactive = self.settlements = 0
        self.sources = sha256()
        self.fallback = []

    def __call__(self,stamp):
        month = stamp.strftime("%Y-%m")
        if month!=self.month:
            self.data = minutes(self.sym,month)
            self.rates = rates(self.sym,month)
            price = RAW/f"{self.sym}-1m-{month}.zip"
            fee = RAW/f"{self.sym}-{month}-api.json"
            if fee.exists():
                self.fallback.append(month)
            else:
                fee = RAW/f"{self.sym}-fundingRate-{month}.zip"
            for source in (price,fee):
                self.sources.update(source.name.encode()+sha256(source.read_bytes()).digest())
            self.month = month
        part = self.data.loc[stamp:stamp+FOUR-MIN]
        if not part.index.equals(pd.date_range(stamp,periods=240,freq=MIN).as_unit(part.index.unit)):
            raise ValueError(f"minute gap {stamp}")
        o,h,l,c,v,q = part.to_numpy().T
        if (not np.isfinite(part.to_numpy()).all() or (l<=0).any() or
                (h<np.maximum(o,c)).any() or (l>np.minimum(o,c)).any() or
                (v<0).any() or (q<0).any() or ((q==0)!=(v==0)).any()):
            raise ValueError(f"invalid OHLCV {stamp}")
        carry = {i:self.rates[ts] for i,ts in enumerate(part.index) if ts in self.rates}
        if stamp.hour%8==0 and 0 not in carry:
            raise ValueError(f"missing funding {stamp}")
        self.blocks += 1
        self.inactive += int((v==0).sum())
        self.settlements += len(carry)
        return part.iloc[:,:4].to_numpy(),carry
