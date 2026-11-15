"""跑一次策略变体并落账，顺便生成一条可以直接粘的 commit message。

为什么需要它：git 记的是"代码长什么样"，记不住"这套参数跑出了什么数"。
没有这层账，半年后你看到 40 个 commit 也无法判断哪个才是最优策略。

用法：
    python scripts/experiment.py --name baseline
    python scripts/experiment.py --name momentum-030 --set momentum_ratio=0.30
    python scripts/experiment.py --name stop-05 --set stop_buffer=0.005 --mc-paths 20000

产物：
    runs/<run_id>/report.txt|report.json|trades.csv|equity.csv
    runs/<run_id>/meta.json     该次运行的参数、commit、环境
    runs/index.csv              所有运行的汇总（入库，用于横向比较）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import pandas as pd

from dtbacktest import runner, store
from dtbacktest.config import Config

ROOT = store.ROOT
RUNS = ROOT / "runs"
INDEX = RUNS / "index.csv"

INDEX_COLS = [
    "run_id", "ts", "name", "git_commit", "git_dirty", "params_json",
    "trades", "win_rate", "expectancy_r", "total_return", "max_dd_pct",
    "pop", "ruin", "mc_median", "mc_worst", "span_years",
]


def git_info() -> tuple[str, bool]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                                  text=True, check=False).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    commit = run("rev-parse", "--short", "HEAD") or "none"
    dirty = bool(run("status", "--porcelain"))
    return commit, dirty


def parse_overrides(pairs: list[str]) -> dict:
    base = asdict(Config())
    out = {}
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"--set 需要 KEY=VALUE，收到 {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if key not in base:
            raise SystemExit(f"未知参数 {key}；可用：{', '.join(sorted(base))}")
        cur = base[key]
        if isinstance(cur, bool):
            val = raw.strip().lower() in {"1", "true", "yes"}
        elif isinstance(cur, int):
            val = int(raw)
        elif isinstance(cur, float):
            val = float(raw)
        else:
            val = raw.strip()
        out[key] = val
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="这次变体的短名，进 commit 标题")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--mc-paths", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--symbols", type=int, default=0, help="0 = 全池")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args(argv)

    overrides = parse_overrides(args.sets)
    cfg = replace(Config(), **overrides)
    stamp = datetime.now().strftime("%Y%m%dT%H%M")
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in args.name)[:40]
    run_id = f"{stamp}_{slug}"
    run_dir = RUNS / run_id

    commit, dirty = git_info()
    print(f"run {run_id} | commit {commit}{' (dirty)' if dirty else ''} | "
          f"overrides {overrides or '无'}", flush=True)

    symbols = None
    if args.symbols:
        from dtbacktest import universe

        symbols = universe.probe_sample(universe.select_universe(store.list_symbols()), args.symbols)

    res = runner.run_pipeline(
        cfg, symbols, out_dir=run_dir, mc_paths=args.mc_paths,
        seed=args.seed, workers=args.workers, log=lambda m: print(m, flush=True),
    )
    s, m, meta = res["summary"], res["mc"], res["meta"]

    meta_obj = {
        "run_id": run_id,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "name": args.name,
        "git_commit": commit,
        "git_dirty": dirty,
        "overrides": overrides,
        "params": asdict(cfg),
        "seed": args.seed,
        "mc_paths": args.mc_paths,
        "universe": meta["universe"],
        "coin_years": res["coin_years"],
        "metrics": {
            "trades": s["trades"], "win_rate": s["win_rate"], "expectancy_r": s["expectancy_r"],
            "total_return": s["total_return"], "max_dd_pct": s["max_dd_pct"],
            "pop": m["pop"], "ruin": m["ruin"], "mc_median": m["median_final"],
            "mc_worst": m["worst_final"], "rejections": s["rejections"],
        },
    }
    (run_dir / "meta.json").write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2),
                                       encoding="utf-8")

    prev = pd.read_csv(INDEX) if INDEX.exists() else pd.DataFrame(columns=INDEX_COLS)
    row = {
        "run_id": run_id, "ts": meta_obj["ts"], "name": args.name,
        "git_commit": commit, "git_dirty": dirty,
        "params_json": json.dumps(overrides, ensure_ascii=False) if overrides else "{}",
        "trades": s["trades"], "win_rate": round(s["win_rate"], 4),
        "expectancy_r": round(s["expectancy_r"], 4), "total_return": round(s["total_return"], 4),
        "max_dd_pct": round(s["max_dd_pct"], 4), "pop": round(m["pop"], 4),
        "ruin": round(m["ruin"], 4), "mc_median": round(m["median_final"], 2),
        "mc_worst": round(m["worst_final"], 2), "span_years": round(meta["span_years"], 2),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    pd.concat([prev, pd.DataFrame([row])], ignore_index=True).to_csv(INDEX, index=False)

    # ---- 打印可直接粘贴的 commit message ----
    def fmt(v) -> str:
        return f"{v:+.3f}" if isinstance(v, float) else str(v)

    lines = [f"exp({slug}): {args.name}", ""]
    if overrides:
        lines.append("参数变更:")
        lines += [f"  {k}: {getattr(Config(), k)} → {v}" for k, v in overrides.items()]
    else:
        lines.append("参数变更: 无（基线复跑）")
    lines.append("")
    lines.append("结果（全池 4H，%d 标的 / %.0f 币·年 / seed %d）:" % (
        meta["universe"], res["coin_years"], args.seed))
    lines.append(f"  成交 {s['trades']} 笔 | 胜率 {s['win_rate']:.1%} | 期望 {fmt(s['expectancy_r'])}R")
    lines.append(f"  总收益 {s['total_return']:+.1%} | 最大回撤 {s['max_dd_pct']:.1%}")
    lines.append(f"  PoP {m['pop']:.1%} | 破产 {m['ruin']:.1%} | "
                 f"中位期末 {m['median_final']:,.0f} | 最差 {m['worst_final']:,.0f}")
    if not prev.empty:
        last = prev.iloc[-1]
        lines.append(f"  对比上一条 [{last['run_id']}]: 成交 {int(last['trades'])}→{s['trades']}, "
                     f"期望 {last['expectancy_r']:+.3f}→{fmt(s['expectancy_r'])}R")
    lines.append("")
    lines.append(f"run: runs/{run_id}/")
    msg = "\n".join(lines)
    (run_dir / "commit_message.txt").write_text(msg + "\n", encoding="utf-8")
    print("\n" + "=" * 70)
    print("可直接使用的 commit message（已存到 runs/%s/commit_message.txt）:" % run_id)
    print("=" * 70)
    print(msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
