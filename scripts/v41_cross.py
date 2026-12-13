"""E03: isolated primary fill replay. Do not splice into a portfolio."""
import numpy as np
import pandas as pd
from dtbacktest.v4 import CFG, FOUR, MIN, PLANS, Position
from scripts.v4_replay import Loader
from scripts.v4_failure_audit import bars, END
from scripts.v41_metrics import OUT


def crosses(high, level):
    return high > level*(1+1e-12)


class CrossPosition(Position):
    def step(self, ts, bar, rate=0., timeout=False):
        defer = self.pending and not crosses(bar[1], self.peak)
        if defer:
            self.pending = False
        result = super().step(ts, bar, rate, timeout)
        if defer and result is None and self.be_time is None:
            self.pending = True
        return result


def trial(start, peak, slip, loader, strict, end=END, *, report_open=False):
    ts, pos = start, None
    first = .95*peak
    while ts+FOUR<=end:
        block,rates = loader(ts)
        if len(block)!=240 or not np.isfinite(block).all():
            raise ValueError("bad minute data")
        for i,bar in enumerate(block):
            stamp = ts+i*MIN
            if pos is None:
                hit = crosses(bar[1],first) if strict else bar[1]>=first
                if not hit:
                    continue
                cls = CrossPosition if strict else Position
                pos = cls(PLANS["primary"],peak,stamp,first,slip)
            row = pos.step(stamp,bar,rates.get(i,0.),stamp>=pos.expires)
            if row:
                return row
        if pos is None:
            return dict(reason="unfilled", r=0., stress=0.)
        ts += FOUR
    if report_open and pos is not None:
        return dict(entry=pos.stamp,first=pos.first,peak=pos.peak,avg=pos.avg,
                    second=pos.second,stop=pos.stop,be_time=pos.be_time,reason="open",
                    unrealized=pos.path[-1],pending=pos.pending,qty=pos.qty)
    raise ValueError("unresolved at sample end")


def validate(t, row):
    for field in ("entry","second","be_time","exit","reason"):
        x,y = getattr(t,field),row[field]
        if not (pd.isna(x) and pd.isna(y)) and x!=y:
            raise ValueError((t.symbol,field,x,y))
    for field in ("r","stress","funding","fee","price"):
        np.testing.assert_allclose(row[field],getattr(t,field),rtol=1e-10,atol=1e-12)


def main():
    d = pd.read_csv(OUT/"features-joined.csv",parse_dates=["entry","second","be_time","exit"])
    touches = pd.read_csv(OUT/"touch-study.csv",parse_dates=["entry"])
    targets = touches[["symbol","entry","kind"]].merge(d.drop(columns="kind"),on=["symbol","entry"],validate="1:1")
    assert len(targets)==len(touches)
    results = []
    for t in targets.itertuples():
        start = t.entry.floor("4h")
        b = bars(t.symbol)
        peak = b.at[pd.Timestamp(t.anchor),"close"]
        slip = CFG.slippage_rate(b.loc[:start-FOUR,"quote_volume"].tail(6).sum())
        loader = Loader(t.symbol,None)
        original = trial(start,peak,slip,loader,False)
        validate(t,original)
        strict = trial(start,peak,slip,loader,True)
        changed = ("exit" not in strict or
                   (strict["exit"]-MIN).floor("4h")!=(t.exit-MIN).floor("4h"))
        result = dict(symbol=t.symbol,kind=t.kind,cooldown_changed=changed,
                      delta_r=strict["r"]-original["r"])
        for prefix, row in [("old",original),("strict",strict)]:
            for key in ("entry","second","be_time","exit","reason","r","stress","funding"):
                result[f"{prefix}_{key}"] = row.get(key)
        results.append(result)
    table = pd.DataFrame(results)
    table.to_csv(OUT/"cross-study.csv",index=False)
    print(table.to_string(index=False))


if __name__=="__main__":
    main()
