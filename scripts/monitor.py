"""V3.4 模拟观察，按已收盘信号获取首次买一，记录本地验证台账。

用法：
  python scripts/monitor.py --test          # 发一条测试消息
  python scripts/monitor.py --once          # 扫一次并推送
  python scripts/monitor.py                 # 4H 循环常驻
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from dtbacktest import universe
from dtbacktest.config import Config
from dtbacktest.strategy_v3 import detect_v3, validation_config

ROOT = Path(__file__).resolve().parent.parent
SECRET = ROOT / "config.local.json"
STATE = ROOT / "data" / "alerted.json"
FAPI = "https://fapi.binance.com"
BOT_USERNAME = "alapha_trading_bot"
LIMIT = 1000   # 4h × 1000 ≈ 166 天；300 根只有 50 天，很多形态在窗口开始前就起涨了


def load_secret() -> dict:
    if not SECRET.exists():
        raise SystemExit(
            "缺少 config.local.json（不入库）。内容：\n"
            '{"telegram_token": "...", "telegram_chat_id": ""}'
        )
    return json.loads(SECRET.read_text(encoding="utf-8"))


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "dtbacktest-monitor/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read()


def tg(token: str, chat_id: str, text: str) -> dict:
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data)
    with urllib.request.urlopen(req, timeout=20) as r:
        response = json.loads(r.read())
    if not response.get("ok"):
        raise ValueError("Telegram rejected notification")
    return response


def resolve_chat_id(token: str) -> str:
    raw = json.loads(_get(f"https://api.telegram.org/bot{token}/getUpdates"))
    for upd in reversed(raw.get("result", [])):
        msg = upd.get("message") or upd.get("channel_post") or {}
        chat = msg.get("chat") or {}
        if chat.get("id"):
            return str(chat["id"])
    return ""


def klines(symbol: str, interval: str = "4h", limit: int = LIMIT) -> pd.DataFrame:
    query = urllib.parse.urlencode(dict(symbol=symbol, interval=interval, limit=limit))
    url = f"{FAPI}/fapi/v1/klines?{query}"
    rows = json.loads(_get(url))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"])
    df["ts"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    closed = df["close_time"].astype("int64") < time.time() * 1000
    bars = df.loc[closed, ["ts", "open", "high", "low", "close", "volume", "quote_volume"]].set_index("ts")
    live = df.loc[~closed]
    if len(live) and len(bars) and live.iloc[0].ts == bars.index[-1] + pd.Timedelta(hours=4):
        bars.attrs["reference_open"] = float(live.iloc[0].open)
        bars.attrs["live_low"] = float(live.iloc[0].low)
    return bars


def active_symbols() -> list[str]:
    info = json.loads(_get(f"{FAPI}/fapi/v1/exchangeInfo"))
    return [s["symbol"] for s in info["symbols"]
            if s["symbol"].endswith("USDT") and s["status"] == "TRADING"
            and s.get("contractType") == "PERPETUAL"]


def scan(cfg: Config):
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())
    for sym in universe.select_universe(active_symbols()):
        encoded = urllib.parse.quote(sym, safe="")
        try:
            bars = klines(sym)
            if len(bars) < 200:
                continue
            boundary = bars.index[-1] + pd.Timedelta(hours=4)
            if boundary != pd.Timestamp.now(tz="UTC").floor("4h"):
                continue
            if universe.base_asset(sym) in universe.excluded_bases(boundary, table):
                continue
            trace = []
            detect_v3(bars, sym, cfg, trace=trace)
            if not trace:
                continue
            last = trace[-1]
            if last["kind"] == "armed":
                # 提前预警：回到首峰 98% 但动能未衰减到位
                observed = pd.Timestamp.now(tz="UTC")
                yield dict(kind="warn", symbol=sym, bar=str(boundary), observed=observed.isoformat(),
                           first_peak=last["first_peak"], pump_start=last["pump_start"],
                           close=last["close"], gap_pct=last["gap_pct"],
                           dif_ratio=last["dif_ratio"], dea_ratio=last["dea_ratio"],
                           peak_age=last["peak_age"], qv24=last["qv24"])
                continue
            if last["kind"] != "pending":
                continue
            event = trace[-1]
            stop = event["first_peak"] * cfg.v3_stop_mult
            target = event["pump_start"] * cfg.v3_target_mult
            ref = float(bars.close.iloc[-1])
            opening = bars.attrs.get("reference_open")
            try:
                book = json.loads(_get(f"{FAPI}/fapi/v1/ticker/bookTicker?symbol={encoded}"))
                bid = float(book["bidPrice"])
                if not bid > 0:
                    raise ValueError("invalid bid")
            except (OSError, ValueError, KeyError):
                bid = None
            observed = pd.Timestamp.now(tz="UTC")
            already_hit = bars.attrs.get("live_low", float("inf")) <= target
            yield dict(symbol=sym, bar=str(boundary), observed=observed.isoformat(),
                             delay_seconds=(observed-boundary).total_seconds(), reference_open=opening,
                             adverse_slippage=(opening-bid)/opening if opening and bid else None,
                             entry=bid, reference=ref, stop=stop, target=target, qv24=event["qv24"],
                             status="no_quote" if bid is None else
                             "paper_quote" if target < bid < stop and not already_hit else "missed")
        except (OSError, ValueError, KeyError) as exc:
            print(f"scan failed {sym}: {type(exc).__name__}", flush=True)


def fmt_warn(s: dict) -> str:
    stamp = pd.Timestamp(s["bar"]).tz_convert("Asia/Shanghai")
    dif = f"{s['dif_ratio']*100:.0f}%" if s["dif_ratio"] is not None else "—"
    dea = f"{s['dea_ratio']*100:.0f}%" if s["dea_ratio"] is not None else "—"
    return (
        f"⏳ V3.4 预警 | {s['symbol']}（条件3 未达标，勿入场）\n"
        f"4H 收盘 {stamp:%m-%d %H:%M} 北京时间\n"
        f"已回到首峰 {s['gap_pct']*100:+.1f}%（首峰 {s['first_peak']:.8g}）\n"
        f"MACD 距首峰：DIF {dif} / DEA {dea}（需 ≤80%）\n"
        f"首峰距今 {s['peak_age']} 根 ｜ 24H 成交额 {s['qv24']/1e6:.1f}M\n"
        f"⚠️ 这只是预警，等正式信号再动手"
    )


def fmt(s: dict) -> str:
    category = {"paper_quote": "🟢 可交易 · 做空", "missed": "🟠 已错过 · 跳过",
                "no_quote": "🟡 报价待确认"}[s["status"]]
    stamp = pd.Timestamp(s["bar"]).tz_convert("Asia/Shanghai")
    message = (f"V3.4 | {category} | {s['symbol']}\n"
               f"4H 确认 {stamp:%m-%d %H:%M} 北京时间\n"
               f"信号收盘 {s['reference']:.8g} · 买一 {s['entry'] if s['entry'] is not None else '暂无'}\n"
               f"4H 收盘止损 {s['stop']:.8g} · 止盈 {s['target']:.8g}\n"
               f"24H 成交额 {s['qv24']/1e6:.1f}M USDT")
    if s["status"] == "paper_quote":
        reward_risk = (s["entry"]-s["target"])/(s["stop"]-s["entry"])
        message += f"\n按参考买一计算，计划盈亏比 {reward_risk:.2f}:1"
    return message


def record(signals, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS signals "
                   "(symbol TEXT, bar TEXT, payload TEXT, PRIMARY KEY(symbol, bar))")
        for signal in signals:
            db.execute("INSERT OR IGNORE INTO signals VALUES (?, ?, ?)",
                       (signal["symbol"], signal["bar"], json.dumps(signal)))


def mark_positions(path, cfg):
    """Sample the price for buying back one unit. Fees and funding are tracked in R."""
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS marks "
                   "(symbol TEXT, bar TEXT, observed TEXT, ask REAL, price_r REAL, reason TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS results "
                   "(symbol TEXT, bar TEXT, funding_r REAL, net_r REAL, PRIMARY KEY(symbol, bar))")
        rows = db.execute("SELECT payload FROM signals s WHERE NOT EXISTS "
                          "(SELECT 1 FROM results r WHERE r.symbol=s.symbol AND r.bar=s.bar)").fetchall()
        for (payload,) in rows:
            s = json.loads(payload)
            if s["status"] != "paper_quote":
                continue
            sym = s["symbol"]
            encoded = urllib.parse.quote(sym, safe="")
            key = (sym, s["bar"])
            D = s["stop"] - s["entry"]
            opened = pd.Timestamp(s["observed"])
            try:
                exit_mark = db.execute("SELECT observed, ask FROM marks WHERE symbol=? AND bar=? "
                                       "AND reason != 'open' ORDER BY observed LIMIT 1", key).fetchone()
                if exit_mark is None:
                    candles = klines(sym)
                    closed = candles[candles.index + pd.Timedelta(hours=4) > opened]
                    ask = float(json.loads(_get(f"{FAPI}/fapi/v1/ticker/bookTicker?symbol={encoded}"))["askPrice"])
                    if not 0 < ask < float("inf"):
                        continue
                    now = pd.Timestamp.now(tz="UTC")
                    reason = "open"
                    if (closed.close > s["stop"]).any():
                        reason = "stop"
                    elif ask <= s["target"]:
                        reason = "target"
                    elif now >= opened + pd.Timedelta(hours=4*cfg.max_hold_bars):
                        reason = "time"
                    db.execute("INSERT INTO marks VALUES (?, ?, ?, ?, ?, ?)",
                               (*key, now.isoformat(), ask, (s["entry"]-ask)/D, reason))
                    db.commit()
                    if reason == "open":
                        continue
                    exit_mark = now.isoformat(), ask
                end, ask = exit_mark
                cursor = int(opened.timestamp()*1000) + 1
                until = int(pd.Timestamp(end).timestamp()*1000)
                funding = 0.
                while cursor <= until:
                    rates = json.loads(_get(f"{FAPI}/fapi/v1/fundingRate?symbol={encoded}"
                                            f"&startTime={cursor}&endTime={until}&limit=1000"))
                    funding += sum(float(r["markPrice"])*float(r["fundingRate"]) for r in rates)
                    if len(rates) < 1000:
                        break
                    cursor = int(rates[-1]["fundingTime"]) + 1
                net = (s["entry"]-ask - cfg.taker_fee*(s["entry"]+ask) + funding)/D
                db.execute("INSERT OR IGNORE INTO results VALUES (?, ?, ?, ?)", (*key, funding/D, net))
                db.commit()
            except (OSError, ValueError, KeyError) as exc:
                print(f"valuation pending {sym}: {type(exc).__name__}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--paper-only", action="store_true", help="Local validation without Telegram")
    ap.add_argument("--summary", action="store_true", help="Read the local forward ledger")
    args = ap.parse_args(argv)

    cfg = validation_config()
    path = ROOT / "out" / "v34_forward.sqlite"
    if args.summary:
        if not path.exists():
            print("Forward signals: 0")
            return 0
        with sqlite3.connect(path) as db:
            signals = [json.loads(row[0]) for row in db.execute("SELECT payload FROM signals")]
            print("Signals by status:", pd.Series([s["status"] for s in signals]).value_counts().to_dict())
            for field in ("delay_seconds", "adverse_slippage"):
                values = [s[field] for s in signals if s.get(field) is not None]
                if values:
                    print(field, "median", pd.Series(values).median())
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='results'").fetchone():
                print("Settled trades, mean net R:", db.execute("SELECT count(*), avg(net_r) FROM results").fetchone())
                print("Worst observed open R:", db.execute("SELECT min(price_r) FROM marks WHERE reason='open'").fetchone()[0])
        return 0
    token = chat = ""
    verified = False
    if not args.paper_only:
        sec = load_secret()
        token = sec.get("telegram_token", "")
        chat = sec.get("telegram_chat_id", "")
        if not token:
            raise SystemExit("缺少 telegram_token")
        try:
            identity = json.loads(_get(f"https://api.telegram.org/bot{token}/getMe"))
        except (OSError, ValueError) as exc:
            cause = getattr(exc, "reason", exc)
            detail = f"{type(cause).__name__}, errno={getattr(cause, 'errno', None)}"
            if args.test:
                raise SystemExit(f"Telegram 身份校验失败 ({detail})") from None
            print(f"Telegram verification pending ({detail}); will retry", flush=True)
        else:
            if identity.get("result", {}).get("username", "").lower() != BOT_USERNAME:
                raise SystemExit(f"配置的机器人与 @{BOT_USERNAME} 不匹配")
            verified = True
        if not chat:
            chat = resolve_chat_id(token)
            if not chat:
                raise SystemExit("拿不到 chat_id，请先给 bot 发 /start")
            sec["telegram_chat_id"] = chat
            SECRET.write_text(json.dumps(sec, ensure_ascii=False, indent=2), encoding="utf-8")
        if args.test:
            try:
                print(tg(token, chat, "V3.4 实时分类通知连接测试").get("ok"))
            except (OSError, ValueError) as exc:
                raise SystemExit(f"Telegram 测试发送失败 ({type(exc).__name__})") from None
            return 0
        print(f"V3.4 monitor started for @{BOT_USERNAME}", flush=True)
    alerted = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    record([], path)
    while True:
        count = 0
        if token and not verified:
            try:
                identity = json.loads(_get(f"https://api.telegram.org/bot{token}/getMe"))
                if identity.get("result", {}).get("username", "").lower() != BOT_USERNAME:
                    raise SystemExit(f"配置的机器人与 @{BOT_USERNAME} 不匹配")
                verified = True
                print(f"Telegram verified @{BOT_USERNAME}", flush=True)
            except (OSError, ValueError) as exc:
                print(f"Telegram verification pending ({type(exc).__name__})", flush=True)
        try:
            for signal in scan(cfg):
                count += 1
                is_warn = signal.get("kind") == "warn"
                if not is_warn:
                    record([signal], path)
                if not verified:
                    continue
                sym = signal["symbol"]
                key = f"{sym}:warn" if is_warn else sym
                bar = signal["bar"]
                prev = alerted.get(key)
                if isinstance(prev, dict) and prev.get("bar") == bar and (
                    is_warn or prev.get("status") != "no_quote" or signal["status"] == "no_quote"
                ):
                    continue
                try:
                    tg(token, chat, fmt_warn(signal) if is_warn else fmt(signal))
                except (ValueError, OSError) as exc:
                    print(f"notify failed {sym}: {type(exc).__name__}", flush=True)
                    continue
                alerted[key] = {"bar": bar, "at": signal["observed"],
                                "status": "warn" if is_warn else signal["status"]}
                if is_warn:
                    print(f"warn sent {sym}", flush=True)
                pending = STATE.with_suffix(".tmp")
                pending.write_text(json.dumps(alerted, ensure_ascii=False), encoding="utf-8")
                pending.replace(STATE)
        except (ValueError, OSError) as exc:
            if args.once:
                raise
            print(f"scan unavailable: {type(exc).__name__}", flush=True)
        mark_positions(path, cfg)
        if not args.quiet:
            print(f"scan complete: {count} signals", flush=True)
        if args.once:
            return 0
        time.sleep(300)


if __name__ == "__main__":
    sys.exit(main())
