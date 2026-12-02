"""V3.5 第二步：十组对照实验（盘中 15m 成交模型 + 组合事件重放）。

关键口径：
- 4H 收盘止损/时间退出 → 路径截止到该 4H 根收盘（ts_exit + 4h）
- 盘中触及止盈 → 截止到首个 15m 触及目标
- 灾难止损 → 截止到首个 15m 触及阈值，成交价 = max(阈值价, 触及时价格) + 滑点
- 组合层重放：早退→仓位释放、冷却、权益、日内熔断、资金费
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dtbacktest import store, universe
from dtbacktest.config import Config
from dtbacktest.strategy_v3 import detect_v3, validation_config

ROOT = store.ROOT
OUT = ROOT / "runs" / "v3.5"
sys.path.insert(0, str(ROOT / "scripts"))


def months_between(t0: pd.Timestamp, t1: pd.Timestamp) -> list[str]:
    return [str(p) for p in pd.period_range(t0 - pd.Timedelta(days=3), t1 + pd.Timedelta(days=3), freq="M")]


def load_15m(sym: str, t0: pd.Timestamp, t1: pd.Timestamp):
    try:
        return store.ensure(sym, (t0 - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
                            (t1 + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
                            months=months_between(t0, t1), interval="15m")
    except Exception:  # noqa: BLE001
        return None


def build_paths(cands: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(cands.to_dict("records"), 1):
        t0, t1 = pd.Timestamp(r["ts_entry"]), pd.Timestamp(r["exit_ts"])
        entry, stop, target = float(r["entry"]), float(r["stop"]), float(r["target"])
        D = stop - entry
        bars = load_15m(r["symbol"], t0, t1)
        rec = dict(symbol=r["symbol"], ts_entry=t0, ts_exit=t1, entry=entry, stop=stop,
                   target=target, D=D, exit_reason=r["exit_reason"], net_r=r["net_r"],
                   fee_r=r["fee_r"], funding_r=r["funding_r"], ok=False)
        if bars is not None and len(bars):
            end_cap = t1 + pd.Timedelta(hours=4, minutes=1)
            seg = bars[(bars.ts >= t0) & (bars.ts < end_cap)]
            if len(seg):
                # 止盈的真实触及时刻（用于截断路径）
                hit_t = seg[seg.low <= target]
                end_ts = hit_t.ts.iloc[0] if len(hit_t) else seg.ts.iloc[-1]
                path = seg[seg.ts <= end_ts]
                if len(path):
                    rec.update(
                        ok=True,
                        mae_r=float((path.high.max() - entry) / D),
                        mfe_r=float((entry - path.low.min()) / D),
                        mae_pct=float((path.high.max() - entry) / entry),
                        mfe_pct=float((entry - path.low.min()) / entry),
                        hold_h=float((end_ts - t0).total_seconds() / 3600.0),
                    )
                    for th in (1.25, 1.5, 2.0):
                        hit = path[(path.high - entry) / D >= th]
                        rec[f"hit_{th}"] = bool(len(hit))
                        rec[f"px_{th}"] = float(hit.high.iloc[0]) if len(hit) else np.nan
                        rec[f"op_{th}"] = float(hit.open.iloc[0]) if len(hit) else np.nan
                        rec[f"t_{th}"] = (hit.ts.iloc[0] - t0).total_seconds() / 3600.0 if len(hit) else np.nan
        rows.append(rec)
        if i % 40 == 0:
            print(f"  paths {i}/{len(cands)}", flush=True)
    return pd.DataFrame(rows)


@dataclass
class Rules:
    name: str
    max_notional_pct: float = 0.0     # 0=off，0.5 = 名义 ≤ 0.5×权益
    min_stop_dist: float = 0.0        # 0=off，0.05 = 入场距止损 <5% 跳过
    disaster_r: float = 0.0           # 0=off
    disaster_slip: float = 0.0        # 滑点（占入场价比例，转成 R）
    risk_mode: str = "v34"            # v34=200U→2%；eq2=始终 2%


def simulate(paths: pd.DataFrame, rules: Rules, cfg: Config) -> dict:
    d = paths[paths.ok].sort_values("ts_entry").reset_index(drop=True)
    equity = cfg.initial_capital
    peak = equity
    max_dd = 0.0
    dd_pct = 0.0
    open_pos: dict[str, dict] = {}
    executed = []
    day = None
    day_start = equity
    day_pnl = 0.0
    consec = 0
    halted = False
    skipped = {"notional": 0, "stop_dist": 0}
    notional_max = 0.0
    exposure_max = 0.0
    cur_notional = 0.0

    def risk_amt(eq):
        if rules.risk_mode == "eq2":
            return max(eq, 0.0) * cfg.risk_pct
        return cfg.risk_amount(eq)

    for r in d.to_dict("records"):
        d0 = pd.Timestamp(r["ts_entry"]).tz_convert("Asia/Shanghai").date()
        if d0 != day:
            day, day_start, day_pnl, consec, halted = d0, equity, 0.0, 0, False

        for sym in [s for s, p in open_pos.items() if p["exit_ts"] <= r["ts_entry"]]:
            p = open_pos.pop(sym)
            cur_notional -= p["notional"]
            equity += p["pnl"]
            day_pnl += p["pnl"]
            consec = consec + 1 if p["pnl"] < 0 else 0
            peak = max(peak, equity)
            dd = equity - peak
            max_dd = min(max_dd, dd)
            if peak > 0:
                dd_pct = min(dd_pct, dd / peak)
            executed.append(p)

        if halted or equity <= cfg.ruin_equity:
            continue
        if day_start > 0 and day_pnl <= -cfg.daily_loss_limit * day_start:
            halted = True
            continue
        if consec >= cfg.max_consecutive_losses:
            halted = True
            continue
        if len(open_pos) >= cfg.max_positions:
            continue

        D = float(r["D"])
        if D <= 0:
            continue
        if rules.min_stop_dist > 0 and D / r["entry"] < rules.min_stop_dist:
            skipped["stop_dist"] += 1
            continue

        risk = risk_amt(equity)
        q = risk / D                       # 单位数量
        notional = q * r["entry"]
        capped = False
        if rules.max_notional_pct > 0 and notional > rules.max_notional_pct * equity:
            notional = rules.max_notional_pct * equity
            q = notional / r["entry"]
            risk = q * D
            capped = True
        if capped:
            skipped["notional"] += 1
        notional_max = max(notional_max, notional)

        # 灾难止损重放
        exit_ts = pd.Timestamp(r.get("exit_ts") or r.get("ts_exit"))
        pnl_r = float(r["net_r"])
        used_disaster = False
        if rules.disaster_r > 0:
            th = rules.disaster_r
            col = f"hit_{th}"
            if bool(r.get(col, False)):
                op = float(r.get(f"op_{th}", np.nan))
                th_px = r["entry"] + th * D
                px = max(th_px, op) if op == op else th_px
                slip_px = rules.disaster_slip * r["entry"]
                exit_px = px + slip_px
                pnl_r = (r["entry"] - exit_px) / D - float(r["fee_r"]) + float(r["funding_r"])
                hours = float(r[f"t_{th}"])
                exit_ts = pd.Timestamp(r["ts_entry"]) + pd.Timedelta(hours=hours)
                used_disaster = True
        pnl = pnl_r * risk
        open_pos[r["symbol"]] = {"symbol": r["symbol"], "pnl": pnl, "risk": risk,
                              "exit_ts": exit_ts, "notional": notional, "r": pnl_r,
                              "disaster": used_disaster}
        cur_notional += notional
        exposure_max = max(exposure_max, cur_notional)

    for sym in list(open_pos):
        p = open_pos.pop(sym)
        equity += p["pnl"]
        executed.append(p)

    rs = np.array([p["r"] for p in executed]) if executed else np.array([0.0])
    pnls = np.array([p["pnl"] for p in executed]) if executed else np.array([0.0])
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    tail = np.sort(rs)[: max(1, int(len(rs) * 0.05))]
    return {
        "rules": rules.name, "trades": len(executed), "net_R": round(float(rs.sum()), 2),
        "exp_R": round(float(rs.mean()), 3), "win": round(float((rs > 0).mean()), 3),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0,
        "pf": round(float(wins.sum() / abs(losses.sum())), 2) if len(losses) and losses.sum() else 0,
        "max_dd_pct": round(float(dd_pct), 4), "worst_R": round(float(rs.min()), 2),
        "cvar95_R": round(float(tail.mean()), 3), "final_equity": round(float(equity), 0),
        "return_pct": round(float(equity / cfg.initial_capital - 1), 4),
        "notional_max": round(float(notional_max), 0), "exposure_max": round(float(exposure_max), 0),
        "skipped_notional": skipped["notional"], "skipped_stop_dist": skipped["stop_dist"],
        "disaster_count": int(sum(1 for p in executed if p["disaster"])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="重新生成候选与路径")
    args = ap.parse_args()
    cfg = validation_config()

    cand_path = OUT / "candidates.csv"
    path_path = OUT / "paths_15m.csv"
    if args.refresh or not cand_path.exists():
        panel = {}
        for s in universe.select_universe(store.list_symbols()):
            try:
                df = store.ensure(s, cfg.start, cfg.end)
            except Exception:  # noqa: BLE001
                continue
            if len(df) >= 200:
                panel[s] = df.set_index("ts")
        print(f"panel {len(panel)}", flush=True)
        rows = []
        for s, df in panel.items():
            tr, _ = detect_v3(df, s, cfg)
            for t in tr:
                rows.append(t.__dict__)
        pd.DataFrame(rows).to_csv(cand_path, index=False)
        print(f"候选 {len(rows)} 笔 -> {cand_path}", flush=True)

    cands = pd.read_csv(cand_path)
    if args.refresh or not path_path.exists():
        paths = build_paths(cands)
        paths.to_csv(path_path, index=False)
        print(f"路径构建完成 -> {path_path}", flush=True)

    paths = pd.read_csv(path_path, parse_dates=["ts_entry", "ts_exit"])
    print(f"可用路径 {int(paths.ok.sum())}/{len(paths)}", flush=True)

    configs = [
        Rules("A0 原版"),
        Rules("A1 名义≤0.5x", max_notional_pct=0.5),
        Rules("A2 止损距离≥5%", min_stop_dist=0.05),
        Rules("A3 A1+A2", max_notional_pct=0.5, min_stop_dist=0.05),
        Rules("B1 灾难1.25R", disaster_r=1.25),
        Rules("B2 灾难1.5R", disaster_r=1.5),
        Rules("B3 灾难2.0R", disaster_r=2.0),
        Rules("C1 A3+B2", max_notional_pct=0.5, min_stop_dist=0.05, disaster_r=1.5),
        Rules("D1 风险恒2%", risk_mode="eq2"),
        Rules("D2 C1+D1", max_notional_pct=0.5, min_stop_dist=0.05, disaster_r=1.5, risk_mode="eq2"),
    ]
    rows = [simulate(paths, r, cfg) for r in configs]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "experiments.csv", index=False)
    print(df.to_string(index=False))

    # 灾难止损滑点压力
    slip_rows = []
    for base_name, thr in (("B1", 1.25), ("B2", 1.5), ("B3", 2.0), ("C1", 1.5), ("D2", 1.5)):
        for slip in (0.0, 0.001, 0.005, 0.01, 0.03, 0.05):
            rules = Rules(f"{base_name} slip{slip*100:.1f}%", disaster_r=thr, disaster_slip=slip,
                          max_notional_pct=0.5 if base_name in ("C1", "D2") else 0.0,
                          min_stop_dist=0.05 if base_name in ("C1", "D2") else 0.0,
                          risk_mode="eq2" if base_name == "D2" else "v34")
            slip_rows.append(simulate(paths, rules, cfg))
    pd.DataFrame(slip_rows).to_csv(OUT / "disaster_slippage.csv", index=False)
    print("\n滑点压力测试 ->", OUT / "disaster_slippage.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
