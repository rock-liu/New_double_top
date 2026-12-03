"""Offline V3.6 research. Run python -m scripts.v36_experiments."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd

from dtbacktest import indicators, store, universe
from dtbacktest.strategy_v3 import detect_v3, validation_config
from scripts.run_v2 import run_portfolio
from scripts.validate_v34_15m import STEP, HOUR4
from types import SimpleNamespace

FRACTIONS = (.85, .90, .95, .98)
MODES = ("E1_macd", "E2_ema", "E3_neck", "E4_retest", "E5_local_stop")


def background(bars, cfg):
    """Yield active context at each 4H close, before any later 15M prices."""
    ema = indicators.ema(bars.close.to_numpy(), 20)
    lows = indicators.rolling_min_exclusive(bars.low.to_numpy(), 50)
    volume = bars.quote_volume.rolling(6).sum().to_numpy()
    peak = start = None
    pulled = False
    for i, bar in enumerate(bars.itertuples()):
        if i < 85:
            continue
        if peak is None:
            if bar.high >= 1.5*lows[i] and ema[i] > ema[i-20]:
                peak, start = bar.high, bar.low
                pulled = False
            continue
        if bar.close < start:
            peak = None
            continue
        if bar.high > 1.03*peak:
            peak, pulled = bar.high, False
            continue
        pulled |= bar.low <= .92*peak
        if pulled and peak/start <= 5 and volume[i] >= cfg.v3_min_qv24:
            yield bar.Index+HOUR4, peak, start


def replay(symbol, tape, contexts, cfg, funding):
    tape = tape.copy()
    close = tape.close
    dif, dea, _ = indicators.macd(close.to_numpy(), 12, 26, 9)
    tape["macd_cross"] = (pd.Series(dif-dea, index=tape.index).shift() >= 0) & (dif < dea)
    tape["ema"] = indicators.ema(close.to_numpy(), 20)
    tape["ema_cross"] = (close.shift() >= tape.ema.shift()) & (close < tape.ema)
    tape["neck"] = tape.low.shift().rolling(8).min()
    tape["local_high"] = tape.high.rolling(8).max()
    segments = tape.index.to_series().diff().ne(STEP).cumsum()
    tape["warm"] = segments.groupby(segments).cumcount() >= 100
    trades = {(f,m): [] for f in FRACTIONS for m in MODES}
    ready = {}
    coverage = 0
    river = []
    candles_by_index = list(tape.itertuples())
    for boundary, peak, start in contexts:
        loc = tape.index.searchsorted(boundary)
        if (loc < 100 or loc+16 >= len(tape) or tape.index[loc] != boundary or not tape.warm.iat[loc]
                or tape.index[loc+16] != boundary+HOUR4):
            continue
        coverage += 1
        candles = candles_by_index[loc:loc+16]
        highest = max(bar.high for bar in candles)
        for fraction in FRACTIONS:
            if highest < fraction*peak:
                continue
            armed = False
            neck = None
            fired = set()
            for bar in candles:
                stamp = bar.Index
                if bar.high > 1.03*peak or bar.close < start:
                    break
                armed |= bar.high >= fraction*peak
                if not armed:
                    continue
                broken = bar.close < bar.neck
                retest = neck is not None and bar.high >= neck and bar.close < neck
                if broken and neck is None:
                    neck = bar.neck
                hits = (bar.macd_cross, bar.ema_cross, broken, retest, broken)
                for mode, hit in zip(MODES, hits):
                    key = fraction, mode
                    entry_at = stamp+STEP
                    if not hit or mode in fired or entry_at < ready.get(key, boundary):
                        continue
                    fired.add(mode)
                    entry = tape.at[entry_at, "open"]
                    stop = bar.local_high*1.03 if mode == "E5_local_stop" else peak*1.15
                    target = start*1.2
                    if not target < entry < stop:
                        continue
                    max_end = entry_at+cfg.max_hold_bars*HOUR4
                    path = tape.loc[entry_at:max_end]
                    consecutive = path.index.to_series().diff().ne(STEP)
                    if consecutive.iloc[1:].any():
                        path = path.iloc[:np.flatnonzero(consecutive.to_numpy()[1:])[0]+1]
                    stop_hit = (path.high >= stop if mode == "E5_local_stop" else
                                (path.close > stop) & ((path.index+STEP).minute == 0) &
                                ((path.index+STEP).hour % 4 == 0))
                    target_hit = path.low <= target
                    hits_idx = np.flatnonzero(stop_hit | target_hit)
                    if len(hits_idx):
                        j = hits_idx[0]
                        candle = path.iloc[j]
                        if stop_hit.iloc[j]:
                            price = max(candle.open, stop) if mode == "E5_local_stop" else candle.close
                        else:
                            price = min(candle.open, target)
                    elif len(path) and path.index[-1] == max_end:
                        j, price = len(path)-1, path.close.iloc[-1]
                    else:
                        ready[key] = max_end+cfg.cooldown_bars*HOUR4
                        continue
                    end = path.index[j]+STEP
                    ready[key] = end+cfg.cooldown_bars*HOUR4
                    fund = funding.loc[(funding.index > entry_at) & (funding.index <= end)].sum()
                    cost = (cfg.taker_fee+.001)*(entry+price)
                    net = (entry-price-cost+fund*entry)/(stop-entry)
                    trade = SimpleNamespace(symbol=symbol, ts_entry=entry_at, exit_ts=end, net_r=net,
                                            entry=float(entry), exit_price=float(price), stop=float(stop),
                                            target=float(target), fraction=fraction, mode=mode)
                    trades[key].append(trade)
                    if symbol == "RIVERUSDT":
                        river.append(vars(trade))
    return trades, coverage, river


def main():
    cfg = validation_config()
    panel, groups, river = {}, {}, []
    count = covered = 0
    price_variants = {f: [] for f in (.92, .95, .98)}
    for symbol in universe.select_universe(store.list_symbols()):
        p4, p15 = store.cache_path(symbol), store.cache_path(symbol,"15m")
        if not p4.exists():
            continue
        bars = pd.read_parquet(p4).set_index("ts").sort_index()
        bars = bars.loc[(bars.index >= pd.Timestamp(cfg.start,tz="UTC")) &
                        (bars.index < pd.Timestamp(cfg.end,tz="UTC"))]
        panel[symbol] = bars
        f = p15.with_name("funding.parquet")
        funding = pd.read_parquet(f)["rate"] if f.exists() else pd.Series(dtype=float,index=pd.DatetimeIndex([],tz="UTC"))
        for fraction, rows in price_variants.items():
            found, _ = detect_v3(bars, symbol, replace(cfg, v3_touch_frac=fraction), funding)
            for trade in found:
                trade.net_r -= .001*(trade.entry+trade.exit_price)/(trade.stop-trade.entry)
            rows.extend(found)
        contexts = list(background(bars,cfg))
        count += len(contexts)
        if not contexts or not p15.exists():
            continue
        tape = pd.read_parquet(p15).set_index("ts").sort_index()
        tape = tape.loc[tape.index < pd.Timestamp(cfg.end,tz="UTC")]
        trades, n, cases = replay(symbol,tape,contexts,cfg,funding)
        covered += n
        river.extend(cases)
        for key, rows in trades.items():
            groups.setdefault(key,[]).extend(rows)
    print("4H contexts / covered",count,covered,flush=True)
    out = store.ROOT/"runs"/"v3.6"
    out.mkdir(parents=True,exist_ok=True)
    summaries, rows = [], []
    for fraction, trades in price_variants.items():
        equity, dd, executed = run_portfolio(trades,cfg,None,panel)
        r = pd.Series([p["trade"].net_r for p in executed],dtype=float)
        summaries.append(dict(fraction=fraction,mode="4H_close",candidates=len(trades),trades=len(r),
                              net_r=r.mean(),win_rate=(r>0).mean(),equity=equity,closed_dd=dd))
    for (fraction, mode), trades in sorted(groups.items()):
        equity, dd, executed = run_portfolio(trades,cfg,None,panel)
        r = pd.Series([p["trade"].net_r for p in executed],dtype=float)
        summaries.append(dict(fraction=fraction,mode=mode,candidates=len(trades),trades=len(r),
                              net_r=r.mean(),win_rate=(r>0).mean(),equity=equity,closed_dd=dd))
        rows.extend(vars(p["trade"]) for p in executed)
    pd.DataFrame(summaries).to_csv(out/"summary.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"trades.csv",index=False)
    pd.DataFrame(river).to_csv(out/"river.csv",index=False)
    (out/"coverage.json").write_text(json.dumps(dict(contexts=count,covered=covered)),encoding="utf8")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
