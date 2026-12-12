"""Causal 4h V1 setups and minute execution for short-only paper research."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import indicators
from .signals import _decay_ok
from .config import Config

MIN = pd.Timedelta(minutes=1)
FOUR = 240*MIN
CFG = Config(double_mult=2)


@dataclass(frozen=True)
class Plan:
    ratio: float = .20
    be: int = 1
    target: int = 5
    mode: str = "limit"
    trail: bool = False


PLANS = {"base":Plan(be=0), "m30":Plan(.30,0), "primary":Plan(), "m30_be":Plan(.30),
         "tp3":Plan(target=3), "be2":Plan(be=2), "partial":Plan(trail=True),
         "weak":Plan(mode="weak"), "failed":Plan(mode="failed")}


class Position:
    def __init__(self, plan, peak, stamp, entry, slip):
        self.plan, self.peak, self.stamp = plan, peak, stamp
        self.expires = stamp+180*FOUR
        self.stop = 1.01*peak
        self.qty = .5 if plan.mode=="limit" else 1.
        self.pending = self.qty==.5
        self.avg = self.first = entry
        self.risk = .035*peak if self.pending else self.stop-entry
        self.slip = slip
        self.cost = self.qty*entry*(CFG.maker_fee if self.pending else CFG.taker_fee)
        self.drag = 0 if self.pending else entry*slip
        self.carry = self.realized = self.mae = self.mfe = 0.
        self.part = self.second = self.be_time = None
        self.path = []

    def pnl(self, price):
        return self.realized+self.qty*(self.avg-price)

    def close(self, ts, price, reason, size=None):
        q = self.qty if size is None else size
        if reason in ("tp","half"):
            self.cost += q*price*CFG.maker_fee
        else:
            self.cost += q*price*CFG.taker_fee
            self.drag += q*price*self.slip
        self.realized += q*(self.avg-price)
        self.qty -= q
        if self.qty:
            self.part = ts
            return
        net = (self.realized+self.carry-self.cost-self.drag)/self.risk
        return dict(entry=self.stamp,exit=ts+MIN,first=self.first,second=self.second,
                    avg=self.avg,peak=self.peak,stop=self.stop,part=self.part,be_time=self.be_time,
                    price=price,reason=reason,dist=self.risk/self.peak,r=net,
                    stress=net-self.drag/self.risk,fee=self.cost/self.risk,
                    funding=self.carry/self.risk,slip=self.drag/self.risk,
                    mfe=self.mfe,mae=self.mae,path=np.array(self.path,dtype="float32"))

    def step(self, ts, bar, rate=0., timeout=False):
        o,h,l,c = bar
        if ts>self.stamp:
            self.carry += rate*self.qty*o
        if timeout:
            return self.close(ts,o,"time")
        # A resting second lot is crossed on the way up. Never add after moving the stop.
        if self.pending and h>=self.peak:
            self.pending = False
            self.second = ts
            self.cost += .5*self.peak*CFG.maker_fee
            self.avg = (self.first+self.peak)/2
            self.qty = 1.
        stopped = h>=self.stop
        worst = max(o,self.stop) if stopped else h
        self.mae = max(self.mae,-self.pnl(worst)/self.risk)
        if stopped:
            return self.close(ts,worst,"stop")
        # Do not use an earlier low to award profit on a newly filled limit.
        usable = c if (ts==self.stamp and self.plan.mode=="limit" and o<self.first) else l
        if self.second==ts and o<self.peak:
            usable = c
        distance = 1.01*self.peak-self.avg
        target = self.avg-self.plan.target*distance
        partial = self.plan.trail and self.part is None
        if partial:
            target = self.avg-3*distance
        hit = usable<=target and (partial or not self.plan.trail)
        self.mfe = max(self.mfe,self.pnl(target if hit else usable)/self.risk)
        if hit:
            if not partial:
                return self.close(ts,target,"tp")
            self.close(ts,target,"half",self.qty/2)
            self.pending = False
        if self.plan.be and self.be_time is None and usable<=self.avg-self.plan.be*distance:
            self.stop = self.avg
            self.be_time = ts+MIN
            self.pending = False
        if self.part is not None:
            self.stop = min(self.stop,usable+2*distance)
        self.path.append((self.pnl(c)+self.carry-self.cost-self.drag)/self.risk)


def entry_at(plan, peak, block):
    """Return minute offset and price, or 240 for a pending next 4h open."""
    if plan.mode=="limit":
        for i,(o,h,_,_) in enumerate(block):
            if h>=.95*peak:
                return i,.95*peak
    else:
        for i in range(0,240,15):
            o,h,c = block[i,0],block[i:i+15,1].max(),block[i+14,3]
            ok = h>=.95*peak and c<o if plan.mode=="weak" else h>=peak and c<peak
            if ok:
                return i+15, None
    return None


class Market:
    def __init__(self,bars,loader):
        self.bars = bars
        self.o,self.h,self.l,self.c = (bars[k].to_numpy() for k in ("open","high","low","close"))
        self.ema = indicators.ema(self.c,20)
        self.dif,self.dea,_ = indicators.macd(self.c)
        self.qv = bars.quote_volume.rolling(6).sum().shift().to_numpy()
        self.low = indicators.rolling_min_exclusive(self.l,50)
        self.triggers = np.flatnonzero(self.h>=2*self.low)
        self.loader = loader
        self.blocks = {}

    def block(self,t):
        if t not in self.blocks:
            stamp = self.bars.index[t]
            values,rates = self.loader(stamp)
            if values.shape!=(240,4) or not np.isfinite(values).all():
                raise ValueError(f"invalid minute block {stamp}")
            # The four-hour open never feeds a signal. Use actual first minute
            # for execution even where the archive carries a stale 4h open.
            agg = [values[:,1].max(),values[:,2].min(),values[-1,3]]
            if not np.allclose(agg,[self.h[t],self.l[t],self.c[t]],rtol=1e-7,atol=1e-12):
                raise ValueError(f"price mismatch {stamp}")
            self.blocks[t] = values,rates,list(pd.date_range(stamp,periods=240,freq=MIN))
        return self.blocks[t]

    def run(self,plan):
        state = "idle"
        anchor = deadline = 0
        pos = None
        t = 85
        while t<len(self.c):
            if state=="idle":
                ix = self.triggers.searchsorted(t)
                if ix==len(self.triggers):
                    return
                anchor = self.triggers[ix]
                t = anchor+1
                state = "watch"
                continue
            stamp = self.bars.index[t]
            peak = self.c[anchor]
            offset = 0
            if state=="next":
                price = self.block(t)[0][0,0]
                if price>=peak or (1.01*peak-price)<.01*peak:
                    state = "idle"
                    t += 1
                    continue
                pos = Position(plan,peak,stamp,price,CFG.slippage_rate(self.qv[t]))
                opened = t
            # A new resting sell order must be above the known market. Do not
            # retroactively fill a marketable limit at a stale, lower price.
            can_rest = plan.mode!="limit" or self.c[t-1]<.95*peak
            if state=="ready" and t<=deadline and can_rest and self.h[t]>=.95*peak:
                # The high can skip an untouched bar, never veto an order filled before a new high.
                if _decay_ok(self.dif[t-1],self.dea[t-1],self.dif[anchor],self.dea[anchor],plan.ratio):
                    values,_,_ = self.block(t)
                    fill = entry_at(plan,peak,values)
                    if fill:
                        offset,price = fill
                        if offset==240:
                            state = "next"
                            t += 1
                            continue
                        if price is None:
                            price = values[offset,0]
                        if plan.mode=="limit" or price<peak:
                            pos = Position(plan,peak,stamp+offset*MIN,price,CFG.slippage_rate(self.qv[t]))
                            opened = t
            if pos is not None:
                state = "held"
                values,rates,stamps = self.block(t)
                for m in range(offset,240):
                    ts = stamps[m]
                    row = pos.step(ts,values[m],rates.get(m,0.),ts>=pos.expires)
                    if row:
                        yield dict(row,anchor=self.bars.index[anchor],priority=self.c[opened-1]/self.c[opened-7]-1)
                        pos = None
                        state = "idle"
                        t += 20
                        break
                t += 1
                continue
            if self.h[t]>self.h[anchor]:
                anchor,state = t,"watch"
            elif state=="watch":
                if self.l[t]<=1.1*self.ema[t]:
                    state = "pull"
            elif state=="pull":
                if self.c[t]<.9*self.ema[t]:
                    state = "watch"
                elif _decay_ok(self.dif[t],self.dea[t],self.dif[anchor],self.dea[anchor],plan.ratio):
                    state,deadline = "ready",t+20
            elif state=="ready" and t>deadline:
                state = "pull"
            t += 1
        if pos is not None:
            yield dict(entry=pos.stamp,reason="open",peak=pos.peak,avg=pos.avg,stop=pos.stop,
                       mae=pos.mae,mfe=pos.mfe,unrealized=pos.path[-1])
        elif state in ("ready","next"):
            yield dict(reason=state,peak=self.c[anchor],anchor=self.bars.index[anchor])
