"""报告：等宽文本表格，版式对齐 image.png；中英双语标签按显示宽度对齐。"""
from __future__ import annotations

import unicodedata

WIDTH = 104
LABEL_W = 50
VALUE_W = 22
NOTE_W = 30


def dwidth(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def _fit(s: str, w: int) -> str:
    if dwidth(s) > w:
        out = ""
        for ch in s:
            if dwidth(out + ch) > w - 1:
                break
            out += ch
        s = out + "…"
    return s + " " * max(0, w - dwidth(s))


def _trunc(s: str, w: int) -> str:
    if dwidth(s) <= w:
        return s
    out = ""
    for ch in s:
        if dwidth(out + ch) > w - 1:
            break
        out += ch
    return out + "…"


def lpad(s: str, w: int) -> str:
    return " " * max(0, w - dwidth(s)) + _trunc(s, w)


def row(label: str, value: str = "", note: str = "") -> str:
    return f"{_fit(label, LABEL_W)}|{lpad(value, VALUE_W)}|{lpad(note, NOTE_W)}"


def section(title: str) -> str:
    return f">>> {title}"


def money(x: float) -> str:
    return f"{x:,.2f}"


def pct(x: float, digits: int = 1, signed: bool = True) -> str:
    return f"{x * 100:+.{digits}f}%" if signed else f"{x * 100:.{digits}f}%"


def build(
    mc: dict,
    shadow: dict,
    meta: dict,
) -> str:
    """mc: montecarlo.metrics()；shadow: 回测层的附加统计；meta: 报告头信息。"""
    init = meta["initial_capital"]
    lines: list[str] = []
    add = lines.append

    add("=" * WIDTH)
    add(f"SIMULATION REPORT: Middle {100 * (1 - mc['cut']):.1f}% ({mc['paths']} Scenarios)".center(WIDTH))
    add("=" * WIDTH)

    add(
        f"Seed {mc['seed']} | Universe {meta['universe']} | MC {mc['method']} "
        f"| Trades/path {mc['trades_per_path']}"
    )
    add(f"Data UTC | Day boundary {meta['day_boundary']} | Window {meta['window']}")
    add("=" * WIDTH)
    add(row("METRIC (指标)", "VALUE (数值)", "RET/PCT (占初始)"))
    add("-" * WIDTH)

    # ---------------- CONFIGURATION ----------------
    add(section("CONFIGURATION (参数配置)"))
    add(row("Initial Capital (初始资金)", money(init), ""))
    add(row("Display Range (显示范围)", f"Middle {100 * (1 - mc['cut']):.1f}%",
            f"Cut {100 * mc['cut']:.2f}%"))
    add(row("Ruin Threshold (破产线)", money(meta["ruin_equity"]),
            f"< {100 * meta['ruin_pct']:.0f}%"))
    add(row("Risk Rule (单笔风险)", f"{money(meta['risk_fixed'])} ≤ {money(meta['risk_switch'])}",
            f"then {100 * meta['risk_pct']:.0f}%"))
    add(row("Edge Model (止损模型)", "Hard +1% / Cond 2 bars", ""))
    add(row("Costs (费用假设)", "Mk .02% Tk .05%", "Slip 5-25bp Fnd 8h"))
    add(row("Leverage (杠杆设置)", f"{meta['leverage']:.0f}x (min 1x)",
            f"notional {meta['lev_used_med']:.2f}x E"))
    add("-" * WIDTH)

    # ---------------- EQUITY PERFORMANCE ----------------
    add(section("EQUITY PERFORMANCE (资金表现)"))
    add(row("Average Final Equity (平均权益)", money(mc["avg_final"]), pct(mc["avg_ret"])))
    add(row("Median Final Equity (中位数权益)", money(mc["median_final"]), pct(mc["median_ret"])))
    if mc.get("median_ci_hi") and mc.get("median_ci_lo"):
        add(row("Median 95% CI (中位数置信区间)",
                f"{mc['median_ci_lo'] / init:.1f}× – {mc['median_ci_hi'] / init:.1f}×",
                mc.get("median_ci_note", "")))
    add(row("Best Case / High Bound (最佳/上限)", money(mc["best_final"]), pct(mc["best_ret"])))
    add(row("Worst Case / Low Bound (最差/下限)", money(mc["worst_final"]), pct(mc["worst_ret"])))
    add("-" * WIDTH)

    # ---------------- RISK PROFILE ----------------
    add(section("RISK PROFILE (风险画像)"))
    add(row("Probability of Profit (区间内胜率)", pct(mc["pop"], 1, False),
            f"In {100 * (1 - mc['cut']):.1f}% Range"))
    add(row("Risk of Ruin (全样本破产率)", pct(mc["ruin"], 1, False), "ALL SCENARIOS"))
    add("-" * WIDTH)

    # ---------------- DRAWDOWN DEPTH ----------------
    add(section("DRAWDOWN DEPTH (回撤深度)"))
    add(row("Avg Max Drawdown (平均最大回撤)", money(abs(mc["avg_dd"])), pct(-abs(mc["avg_dd_pct"]))))
    add(row("Worst Max Drawdown (最差最大回撤)", money(abs(mc["worst_dd"])), pct(-abs(mc["worst_dd_pct"]))))
    add(row("Best Max Drawdown (最小最大回撤)", money(abs(mc["best_dd"])), pct(-abs(mc["best_dd_pct"]))))
    add("-" * WIDTH)

    # ---------------- STREAKS ----------------
    add(section("STREAKS (连败统计)"))
    add(row("Avg Losing Streak (平均连败次数)", f"{mc['avg_streak']:.1f} x", ""))
    add(row("Worst Losing Streak (最大连败次数)", f"{mc['worst_streak']} x",
            "Extreme Risk" if mc["worst_streak"] >= 8 else ""))
    add(row("Best Losing Streak (最小连败次数)", f"{mc['best_streak']} x",
            "Best Luck" if mc["best_streak"] <= 3 else ""))
    add("-" * WIDTH)

    # ---------------- DATA SUFFICIENCY ----------------
    add(section("DATA SUFFICIENCY (数据充分性)"))
    add(row(f"Trades ≥ 1000 (成交笔数)", f"{meta['trades']}", "PASS" if meta["trades_ok"] else "FAIL"))
    add(row("Span ≥ 4 Years (样本跨度)", f"{meta['span_years']:.2f} y",
            "PASS" if meta["span_ok"] else "FAIL"))
    add(row("Bull/Bear Covered (牛熊覆盖)", meta["coverage_verdict"], meta["coverage"]))
    add("-" * WIDTH)

    # ---------------- EDGE ----------------
    add(section("EDGE (优势)"))
    add(row("Win Rate (胜率)", pct(shadow["win_rate"], 1, False), ""))
    add(row("Expectancy (期望R)", f"{shadow['expectancy_r']:+.3f} R", ""))
    add(row("Payoff (盈亏比)", f"{shadow['payoff']:.2f}", ""))
    add(row("Avg Hold (平均持仓)", f"{shadow['avg_bars']:.0f} bars", ""))
    add(row("Cost Drag (摩擦)", f"{shadow['fees_r']:.3f} R/trade", "fee+slip+funding"))
    cond = shadow.get("cond", 0)
    add(row("Cond Stop (条件式止损)", f"{cond}/{shadow.get('trades', 0)}",
            "unreachable" if cond == 0 else ""))
    add(row("Exit Mix (离场构成)", shadow["exit_mix"], ""))
    add("=" * WIDTH)
    return "\n".join(lines)
