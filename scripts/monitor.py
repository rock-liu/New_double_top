"""C2 实时监测：扫描币安 USDⓈ-M 永续，把"第二峰 + MACD 减弱"的信号推送到 Telegram。

信号定义 = V3-C2（docs/strategy-v3.md）：
  拉升 1.5x → 首峰 → 回撤 8% → 收盘回到首峰 98% 且 DIF/DEA <= 首峰 80% → 次根开盘做空
  止损 = 首峰 × 1.2，止盈 = 起涨点 × 1.2，且 24h 成交额 >= 5000 万 U

用法：
  python scripts/monitor.py --test          # 发一条测试消息
  python scripts/monitor.py --once          # 扫一次并推送
  python scripts/monitor.py                 # 4H 循环常驻
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dtbacktest import store
from dtbacktest.config import Config
from dtbacktest.strategy_v3 import detect_v3

ROOT = Path(__file__).resolve().parent.parent
SECRET = ROOT / "config.local.json"
STATE = ROOT / "data" / "alerted.json"
FAPI = "https://fapi.binance.com"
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
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text,
                                   "parse_mode": "HTML", "disable_web_page_preview": "true"}).encode()
    req = urllib.request.Request(f"{FAPI and 'https://api.telegram.org'}/bot{token}/sendMessage", data=data)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def resolve_chat_id(token: str) -> str:
    raw = json.loads(_get(f"https://api.telegram.org/bot{token}/getUpdates"))
    for upd in reversed(raw.get("result", [])):
        msg = upd.get("message") or upd.get("channel_post") or {}
        chat = msg.get("chat") or {}
        if chat.get("id"):
            return str(chat["id"])
    return ""


def klines(symbol: str, interval: str = "4h", limit: int = LIMIT) -> pd.DataFrame:
    url = f"{FAPI}/fapi/v1/klines?symbol={symbol}&interval={interval}&limit={limit}"
    rows = json.loads(_get(url))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"])
    df["ts"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume", "quote_volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    # 丢掉未收盘的最后一根
    return df[["ts", "open", "high", "low", "close", "volume", "quote_volume"]].iloc[:-1].set_index("ts")


def active_symbols() -> list[str]:
    info = json.loads(_get(f"{FAPI}/fapi/v1/exchangeInfo"))
    return [s["symbol"] for s in info["symbols"]
            if s["symbol"].endswith("USDT") and s["status"] == "TRADING"
            and s.get("contractType") == "PERPETUAL"]


def scan(cfg: Config) -> list[dict]:
    sigs = []
    for sym in active_symbols():
        try:
            bars = klines(sym)
        except Exception:  # noqa: BLE001
            continue
        if len(bars) < 200:
            continue
        try:
            trades, _ = detect_v3(bars, sym, cfg)
        except Exception:  # noqa: BLE001
            continue
        last = bars.index[-1]
        for t in trades:
            if t.ts_entry != last:
                continue
            qv24 = float(bars["quote_volume"].tail(6).sum())
            if qv24 < 5e7:
                continue
            sigs.append({
                "symbol": sym, "bar": str(last), "entry": t.entry,
                "stop": t.stop, "target": t.target, "first_peak": t.first_peak,
                "pump_start": t.pump_start, "qv24": qv24,
                "risk_pct": (t.stop - t.entry) / t.entry * 100,
                "reward_pct": (t.entry - t.target) / t.entry * 100,
            })
    return sigs


def fmt(s: dict) -> str:
    return (
        f"🔻 <b>{s['symbol']}</b> 双顶做空信号（4H 收盘 {s['bar'][:16]}）\n"
        f"入场 <b>{s['entry']:.6g}</b>（市价）\n"
        f"止损 <code>{s['stop']:.6g}</code>（+{s['risk_pct']:.1f}%）\n"
        f"止盈 <code>{s['target']:.6g}</code>（-{s['reward_pct']:.1f}%）\n"
        f"首峰 {s['first_peak']:.6g} ｜ 起涨点 {s['pump_start']:.6g}\n"
        f"24h 成交额 {s['qv24'] / 1e6:.0f}M ｜ 建议仓位: 权益的 {0.02 / (s['risk_pct'] / 100):.1f}×（2% 风险）"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    cfg = replace(Config(), double_mult=1.5)
    sec = load_secret()
    token = sec.get("telegram_token", "")
    chat = sec.get("telegram_chat_id", "")
    if not token:
        raise SystemExit("config.local.json 里没有 telegram_token")
    if not chat:
        chat = resolve_chat_id(token)
        if not chat:
            raise SystemExit("拿不到 chat_id：请先在 Telegram 里给 bot 发一句 /start，再重跑")
        sec["telegram_chat_id"] = chat
        SECRET.write_text(json.dumps(sec, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已记录 chat_id={chat}")

    if args.test:
        r = tg(token, chat, "✅ dtbacktest 监控已连通（C2 信号推送测试）")
        print(r.get("ok"), r.get("description", ""))
        return 0

    alerted = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    while True:
        now = datetime.now(timezone.utc)
        sigs = scan(cfg)
        fresh = []
        for s in sigs:
            prev = alerted.get(s["symbol"])
            bar = s["bar"]
            if isinstance(prev, dict):
                # 同一形态连续多根都满足：20 小时内只推第一次，避免刷屏
                try:
                    last = datetime.fromisoformat(prev["at"])
                    if (now - last).total_seconds() < 20 * 3600:
                        continue
                except Exception:  # noqa: BLE001
                    pass
                if prev.get("bar") == bar:
                    continue
            elif prev == bar:
                continue
            fresh.append(s)
        for s in fresh:
            try:
                tg(token, chat, fmt(s))
                alerted[s["symbol"]] = {"bar": s["bar"], "at": now.isoformat(timespec="seconds")}
                print(f"[{now:%H:%M}] 已推送 {s['symbol']} @ {s['entry']:.6g}")
            except Exception as exc:  # noqa: BLE001
                print(f"推送失败 {s['symbol']}: {exc}")
        if not args.quiet:
            print(f"[{now:%H:%M}] 扫描完成：候选 {len(sigs)}，新信号 {len(fresh)}", flush=True)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(alerted, ensure_ascii=False), encoding="utf-8")
        if args.once:
            return 0
        time.sleep(300)


if __name__ == "__main__":
    sys.exit(main())
