"""H29. Public point-in-time contract grids. Never use these rules for earlier dates."""
from decimal import Decimal as D,ROUND_CEILING
from hashlib import sha256
import json
import pandas as pd
from scripts.v4_data import public
from scripts.v41_h20_seed import BASE,INPUTS,SEED_AT,inspect_frame
from scripts.v41_metrics import CACHE,OUT

DIR = CACHE/"h29"
BUDGET = D("25")


def get(endpoint):
    if endpoint not in ("exchangeInfo","premiumIndex"):
        raise ValueError("unsupported public data")
    DIR.mkdir(parents=True,exist_ok=True)
    path = DIR/(endpoint+".json")
    if not path.exists():
        data = public(endpoint)
        with path.open("x",encoding="utf8") as f:
            json.dump(dict(data=data,observed_at=str(pd.Timestamp.now(tz="UTC"))),f)
    record = json.loads(path.read_text())
    rows = record["data"] if endpoint=="premiumIndex" else record["data"]["symbols"]
    mapping = {i["symbol"]:i for i in rows}
    if len(mapping)!=len(rows):
        raise ValueError("ambiguous symbol")
    return mapping,dict(observed_at=record["observed_at"],sha256=sha256(path.read_bytes()).hexdigest(),
                        url="https://fapi.binance.com/fapi/v1/"+endpoint)


def grid(row,mark,volume):
    marks = {f["filterType"]:f for f in row["filters"]}
    px = marks["PRICE_FILTER"]
    quote = D(mark["markPrice"])
    volume = D(str(volume))
    tick = D(px["tickSize"])
    low,high = D(px["minPrice"]),D(px["maxPrice"])
    limit,market = marks["LOT_SIZE"],marks["MARKET_LOT_SIZE"]
    minimum = D(marks["MIN_NOTIONAL"]["notional"])
    control = marks["POSITION_RISK_CONTROL"]["positionControlSide"]
    if min(quote,tick,volume,minimum)<=0 or low%tick!=0:
        raise ValueError("invalid grid")
    for lot in (limit,market):
        if D(lot["stepSize"])<=0 or D(lot["minQty"])%D(lot["stepSize"])!=0:
            raise ValueError("unexpected quantity grid")
    def ceil(p):
        return (p/tick).to_integral_value(rounding=ROUND_CEILING)*tick
    first = ceil(quote)
    peak = ceil(first/D(".95"))
    stop = ceil(peak*D("1.01"))
    def valid(lot,x):
        q0 = D(lot["minQty"])
        return q0<=x<=D(lot["maxQty"]) and (x-q0)%D(lot["stepSize"])==0
    def screen(active):
        lot = market if active else limit
        step = D(lot["stepSize"])
        distance = stop-quote if active else 2*stop-first-peak
        price = quote if active else first
        count = 1 if active else 2
        raw = min(BUDGET/distance,volume/28800/count)
        size = (raw//step)*step
        issues = []
        if (row["status"]!="TRADING" or row["contractType"]!="PERPETUAL"
                or row["quoteAsset"]!="USDT" or control not in ("NONE","LONG")
                or "MARKET" not in row["orderTypes"] or (not active and "LIMIT" not in row["orderTypes"])):
            issues.append("status")
        if not low<=first<peak<stop<=high:
            issues.append("price")
        if not active and first<quote*D(marks["PERCENT_PRICE"]["multiplierDown"]):
            issues.append("percent")
        if not valid(lot,size) or (active and not valid(limit,size)):
            issues.append("lot")
        if size*price<minimum:
            issues.append("notional")
        if not all(valid(market,size*x) and valid(limit,size*x) for x in range(1,count+1)):
            issues.append("exit_size")
        return dict(qty=size,risk=size*distance,notional=size*price,
                    lost=1-size/raw,status="|".join(issues) or "pass")
    base = dict(symbol=row["symbol"],trading=row["status"],opening_control=control,
                price_time=str(pd.Timestamp(mark["time"],unit="ms",tz="UTC")),
                mark=quote,first=first,peak=peak,stop=stop,tick=tick,min_price=low,max_price=high,
                min_notional=minimum,volume=volume,sell_floor=marks["PERCENT_PRICE"]["multiplierDown"])
    for key,lot in [("l",limit),("m",market)]:
        for field in ["minQty","maxQty","stepSize"]:
            base[key+"_"+field] = lot[field]
    for key,active in [("two",False),("one",True)]:
        base.update({key+"_"+k:v for k,v in screen(active).items()})
    return base


def main():
    symbols,meta = get("exchangeInfo")
    marks,prices = get("premiumIndex")
    table = pd.read_csv(BASE/"seed.csv")
    seen = pd.Timestamp(prices["observed_at"])
    if len(table)!=521 or not table.symbol.is_unique or abs(pd.Timestamp(meta["observed_at"])-seen)>pd.Timedelta(minutes=2):
        raise ValueError("bad snapshot pair or roster")
    rows = []
    for r in table.itertuples():
        name = r.symbol
        frame = pd.read_parquet(INPUTS/f"{name}.parquet")
        if inspect_frame(frame,SEED_AT)["sha256"]!=r.sha256:
            raise ValueError("seed changed")
        if name not in symbols or name not in marks:
            rows.append(dict(symbol=name,two_status="missing",one_status="missing"))
            continue
        mark = marks[name]
        if abs(seen-pd.Timestamp(mark["time"],unit="ms",tz="UTC"))>pd.Timedelta(minutes=2):
            raise ValueError("stale mark")
        rows.append(grid(symbols[name],mark,frame.volume.tail(6).sum()))
    data = pd.DataFrame(rows)
    name = OUT/"h29-grid.csv"
    data.to_csv(name,index=False)
    summary = dict(rules=meta,marks=prices,volume_cutoff=str(SEED_AT),risk=str(BUDGET),
                   grid=sha256(name.read_bytes().replace(b"\r\n",b"\n")).hexdigest())
    (OUT/"h29-source.json").write_text(json.dumps(summary,indent=2)+"\n")
    for key in ("two","one"):
        print(key,data[key+"_status"].value_counts())
        ok = data[data[key+"_status"]=="pass"]
        print("notional min",ok[key+"_notional"].min(),"max size reduction",float(ok[key+"_lost"].max()))
        print(data.loc[data[key+"_status"]!="pass",["symbol",key+"_status",key+"_notional"]].head())


if __name__=="__main__":
    main()
