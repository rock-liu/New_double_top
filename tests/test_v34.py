import json
import sqlite3
from dataclasses import replace

import numpy as np
import pandas as pd

from dtbacktest.strategy_v3 import detect_v3, validation_config
from scripts import monitor


def test_closed_signal_precedes_entry_and_open_trade_is_not_realized():
    cfg = replace(validation_config(), lookback=5, macd_slow=4, macd_fast=2, macd_signal=2)
    n = 44
    times = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    bars = pd.DataFrame(dict(open=1., high=1., low=.99, close=1., quote_volume=1e7), index=times)
    bars.iloc[-3, :4] = [1., 1.8, 1., 1.8]
    bars.iloc[-2, :4] = [1.7, 1.79, 1.6, 1.78]
    bars.iloc[-1, :4] = [1.78, 1.79, 1.65, 1.68]
    cfg = replace(cfg, v3_momentum_ratio=100.)
    trace = []
    detect_v3(bars.iloc[:-1], "X", cfg, trace=trace)
    assert trace[-1]["kind"] == "pending"
    assert trace[-1]["ts"] == times[-2]
    assert not detect_v3(bars, "X", cfg)[0]
    bars.loc[times[-1], ["low", "quote_volume"]] = [1.1, 1.]
    trades, _ = detect_v3(bars, "X", cfg)
    assert trades[0].ts_entry == times[-1]
    assert trades[0].qv24 == 6e7


def test_forward_first_quote_and_exit_are_persisted(tmp_path, monkeypatch):
    path = tmp_path / "ledger.sqlite"
    signal = dict(symbol="X", bar="2025-01-01", observed=pd.Timestamp.now(tz="UTC").isoformat(),
                  entry=10., stop=12., target=8., status="paper_quote")
    monitor.record([signal, dict(signal, entry=11.)], path)
    candles = pd.DataFrame({"close": [10.]}, index=pd.date_range("2024-12-30", periods=1, tz="UTC"))
    monkeypatch.setattr(monitor, "klines", lambda sym: candles)
    monkeypatch.setattr(monitor, "_get", lambda url: b'[]' if "fundingRate" in url else b'{"askPrice":"8"}')
    monitor.mark_positions(path, validation_config())
    monitor.mark_positions(path, validation_config())
    with sqlite3.connect(path) as db:
        assert json.loads(db.execute("select payload from signals").fetchone()[0])["entry"] == 10.
        assert db.execute("select reason from marks").fetchall() == [("target",)]
        assert np.isclose(db.execute("select net_r from results").fetchone()[0], (2-.0005*18)/2)


def test_scan_prices_closed_signal_from_current_book(monkeypatch):
    boundary = pd.Timestamp.now(tz="UTC").floor("4h")
    times = pd.date_range(end=boundary-pd.Timedelta(hours=4), periods=205, freq="4h")
    bars = pd.DataFrame({"close": 10.}, index=times)
    bars.attrs.update(reference_open=10., live_low=9.8)
    monkeypatch.setattr(monitor, "active_symbols", lambda: ["MOCKUSDT"])
    monkeypatch.setattr(monitor, "klines", lambda sym: bars)
    monkeypatch.setattr(monitor, "_get", lambda url: b'{"bidPrice":"9.9"}')
    def pending(bars, sym, cfg, trace):
        trace.append(dict(kind="pending", ts=bars.index[-1], first_peak=10., pump_start=7., qv24=6e7))
    monkeypatch.setattr(monitor, "detect_v3", pending)
    signal, = monitor.scan(validation_config())
    assert signal["bar"] == str(boundary)
    assert signal["entry"] == 9.9 and signal["status"] == "paper_quote"
    assert np.isclose(signal["adverse_slippage"], .01)
    bars.attrs["live_low"] = 8.
    assert next(monitor.scan(validation_config()))["status"] == "missed"
