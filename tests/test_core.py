"""单元测试：指标、资金规则、标的池归一、状态机不变量。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dtbacktest import indicators as ind
from dtbacktest import universe
from dtbacktest.config import Config
from dtbacktest.signals import detect_trades


# ----------------------------- 指标 ----------------------------- #
def test_ema_matches_pandas_and_decays():
    x = np.arange(1, 101, dtype="float64")
    got = ind.ema(x, 20)
    want = pd.Series(x).ewm(span=20, adjust=False).mean().to_numpy()
    np.testing.assert_allclose(got, want)
    # 常数列的 EMA 恒等于自身
    const = np.full(50, 7.0)
    np.testing.assert_allclose(ind.ema(const, 10), const)


def test_rolling_min_exclusive_shift():
    x = np.array([5.0, 3.0, 4.0, 1.0, 9.0])
    got = ind.rolling_min_exclusive(x, 2)
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == 3.0   # min(x[0], x[1])
    assert got[3] == 3.0   # min(x[1], x[2])
    assert got[4] == 1.0   # min(x[2], x[3])


def test_atr_positive_and_bounded():
    h = np.array([2.0, 3.0, 4.0, 5.0] * 10)
    lo = np.array([1.0, 2.0, 3.0, 4.0] * 10)
    c = np.array([1.5, 2.5, 3.5, 4.5] * 10)
    a = ind.atr(h, lo, c, 14)
    assert np.all(a > 0)
    assert np.all(a <= 3.5 + 1e-9), "ATR 不应超过该序列的最大 TR"

    # 恒定振幅序列：ATR 收敛到该振幅
    hh, ll, cc = np.full(200, 2.0), np.full(200, 1.0), np.full(200, 1.5)
    aa = ind.atr(hh, ll, cc, 14)
    assert aa[-1] == pytest.approx(1.0)


# ----------------------------- 资金 ----------------------------- #
def test_risk_fixed_then_compounding():
    cfg = Config()
    assert cfg.ruin_equity == pytest.approx(2_500.0)
    assert cfg.risk_amount(10_000) == pytest.approx(200.0)
    assert cfg.risk_amount(20_000) == pytest.approx(200.0)   # 边界仍固定
    assert cfg.risk_amount(20_001) == pytest.approx(400.02)  # 跨过即复利
    assert cfg.risk_amount(50_000) == pytest.approx(1_000.0)


def test_slippage_buckets():
    cfg = Config()
    assert cfg.slippage_rate(2e8) == pytest.approx(5 / 10_000)
    assert cfg.slippage_rate(5e7) == pytest.approx(10 / 10_000)
    assert cfg.slippage_rate(1e6) == pytest.approx(25 / 10_000)


# ----------------------------- 标的池 ----------------------------- #
def test_base_asset_and_scaling():
    assert universe.base_asset("1000BONKUSDT") == "BONK"
    assert universe.base_asset("1000000BOBUSDT") == "BOB"
    assert universe.base_asset("BTCUSDT") == "BTC"
    assert universe.scale_of("1000BONKUSDT") == 1000.0
    assert universe.scale_of("BTCUSDT") == 1.0


def test_stock_and_leveraged_tokens_excluded():
    assert universe.is_stock_like("META")
    assert universe.is_stock_like("HK0992")
    assert universe.is_stock_like("CSOPSAMSUNG2L")
    assert not universe.is_stock_like("BONK")
    pool = universe.select_universe(["METAUSDT", "BTCUSDT", "CSOPSAMSUNG2LUSDT", "BTCDOMUSDT"])
    assert pool == ["BTCUSDT"]


def test_probe_sample_deterministic_and_spread():
    syms = [f"S{i:04d}USDT" for i in range(100)]
    a = universe.probe_sample(syms, 10)
    b = universe.probe_sample(syms, 10)
    assert a == b
    assert len(a) == 10
    assert a[0] == syms[0]
    assert len(set(a)) == 10


# ----------------------------- 状态机 ----------------------------- #
def _synthetic(seed: int = 7, n: int = 3000) -> pd.DataFrame:
    """造一段带若干次暴涨-回踩-二次冲高的价格序列，用于状态机不变量检查。"""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2023-01-01", periods=n, freq="4h", tz="UTC")
    ret = rng.normal(0, 0.012, n)
    # 每 400 根插入一次"翻倍然后回踩"
    for start in range(200, n - 600, 400):
        ret[start:start + 60] += 0.02          # 快速上涨
        ret[start + 60:start + 120] -= 0.009   # 回踩
        ret[start + 120:start + 190] += 0.012  # 二次冲高
        ret[start + 190:start + 260] -= 0.014  # 下跌
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.concatenate(([100.0], close[:-1]))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
    qv = np.full(n, 5e7)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": np.full(n, 100.0), "quote_volume": qv},
        index=ts,
    )


def test_signal_invariants():
    cfg = Config()
    bars = _synthetic()
    trades, stats = detect_trades(bars, "TESTUSDT", cfg)
    assert stats.cond1 >= 1, "合成的翻倍行情至少应触发一次条件1"
    for t in trades:
        assert len(t.entries) in (1, 2)
        assert sum(f.weight for f in t.entries) <= pytest.approx(1.0)
        p_high = t.p_high
        assert t.stop == pytest.approx(p_high * (1 + cfg.stop_buffer))
        avg_full = 0.975 * p_high
        D = t.stop - avg_full
        assert t.tp == pytest.approx(avg_full - cfg.tp_r * D)
        assert t.exit_reason in {"tp", "stop", "cond", "time"}
        assert 0 <= t.bars_held <= cfg.max_hold_bars
        for f in t.entries:
            assert f.price >= 0.95 * p_high - 1e-9


def test_entry_never_above_stop():
    """跳空成交价可以高于前高，但绝不允许 >= 硬止损——否则"止损"会变成盈利离场。"""
    cfg = Config()
    for seed in (7, 11, 23):
        bars = _synthetic(seed=seed)
        trades, _ = detect_trades(bars, "TESTUSDT", cfg)
        for t in trades:
            for f in t.entries:
                assert f.price < t.stop, f"entry {f.price} >= stop {t.stop}"


def test_vectorized_sim_matches_scalar():
    """向量化路径模拟必须与标量参考实现逐条一致——置信区间依赖它。"""
    from dtbacktest import montecarlo as mc

    cfg = Config()
    rng = np.random.default_rng(3)
    paths, n = 40, 120
    rs = rng.normal(0.2, 2.0, (paths, n))
    gs = rng.exponential(0.7, (paths, n))

    eq, dd, pct, streak = mc.simulate_matrix(cfg, rs, gs)
    for p in range(paths):
        e, d, pc, s, _min_eq, _ruined = mc._simulate_one(cfg, rs[p], gs[p])
        assert eq[p] == pytest.approx(e, abs=1e-6)
        assert dd[p] == pytest.approx(d, abs=1e-6)
        assert pct[p] == pytest.approx(pc, abs=1e-9)
        assert streak[p] == s


def test_bootstrap_ci_width_positive():
    from dtbacktest import montecarlo as mc

    cfg = Config()
    rng = np.random.default_rng(5)
    r = rng.normal(0.25, 1.8, 200)
    g = np.full(200, 2.0)
    ci = mc.bootstrap_median_ci(cfg, r, g, n_boot=20, n_paths=200)
    assert ci["hi"] > ci["lo"]
    assert ci["lo"] > 0


def test_no_overlapping_positions_per_symbol():
    cfg = Config()
    bars = _synthetic(seed=11)
    trades, _ = detect_trades(bars, "TESTUSDT", cfg)
    trades = sorted(trades, key=lambda t: t.i_entry)
    for a, b in zip(trades, trades[1:]):
        assert b.i_entry > a.exit_i, "同一币不允许多笔重叠持仓"
        assert b.i_entry >= a.exit_i + cfg.cooldown_bars, "止损/离场后须冷却"
