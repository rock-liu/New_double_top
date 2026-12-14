"""H56: impact of observable prices after the first stop print, at fixed exposure."""
import numpy as np
import pandas as pd
from scripts.v41_joint_stress import original, metrics, shock, reprice, BEGIN, CUT, OUT, KEY, MIN


def adjust(d):
    if (not d.reason.eq("stop").all() or d.duplicated(KEY).any()
            or not d.wait_ms.notna().eq(d.vwap.notna()).all()
            or not d.wait_ms.notna().eq(d.q60 >= d.quantity * (1 - 1e-12)).all()
            or not d.offset_ms.between(1, 60000).all()):
        raise ValueError("invalid stop panel")
    if d.peak60.isna().any():
        raise ValueError("no print within 60s, cannot estimate price stress")
    proxy = d.vwap.fillna(d.peak60)
    if not np.isfinite(proxy).all() or (proxy <= 0).any():
        raise ValueError("invalid adverse price")
    return np.maximum(d.price, proxy)


def breakdown(d):
    rows = []
    for name, part in [("full", d), ("early", d[d.entry < CUT]), ("later", d[d.entry >= CUT])]:
        for moved, g in [("all", part), ("initial", part[~part.moved]), ("moved", part[part.moved])]:
            delta = (g.adverse/g.price-1)*10000
            counts = {c: int((g[c] < g.quantity*(1-1e-12)).sum()) for c in ["q1", "q10", "remaining", "q60"]}
            rows.append(dict(period=name, stop=moved, n=len(g), **counts,
                             wait_median_ms=g.wait_ms.median(), wait_p95_ms=g.wait_ms.quantile(.95),
                             worse=(delta>0).sum(), avg_bp=delta.mean(), p95_bp=delta.quantile(.95),
                             max_bp=delta.max()))
    return pd.DataFrame(rows)


def main():
    data = pd.read_csv(OUT/"h56-stops.csv", parse_dates=["entry", "stamp"], float_precision="round_trip")
    subset = pd.read_csv(OUT/"h54-post-trigger.csv", parse_dates=["entry", "stamp"], float_precision="round_trip")
    stop = subset[subset.reason == "stop"].copy()
    if len(data)!=318 or len(stop)!=24 or len(subset)!=30:
        raise ValueError("incomplete panel")
    cols = KEY + ["trade_sha", "minute_sha", "offset_ms", "remaining", "q60", "vwap", "wait_ms"]
    pd.testing.assert_frame_equal(stop[cols].reset_index(drop=True),
        stop[KEY].merge(data[cols], how="left", on=KEY, validate="1:1"), check_exact=True)
    data["adverse"] = adjust(data)
    book = original()
    panel = book.merge(data[KEY+["price", "stamp", "quantity", "adverse"]], how="left", on=KEY,
                       suffixes=("", "_tape"), validate="1:1")
    stop = panel[panel.reason == "stop"]
    if (len(stop)!=len(data) or not stop.stamp.eq(stop.exit-MIN).all()
            or not stop.price.eq(stop.price_tape).all()):
        raise ValueError("unexpected stop timing or price")
    np.testing.assert_allclose(stop.quantity, stop.risk/stop.unit, rtol=1e-10)
    stressed = reprice(book, book["first"], panel.adverse.fillna(panel.price))
    targets = subset[subset.reason != "stop"]
    rows = []
    for name, b in [("base",book), ("post",stressed),
                    ("post+six",shock(stressed.drop(columns="affected"),targets))]:
        for period, start in [("full", BEGIN), ("later", CUT)]:
            stats = metrics(b[b.entry>=start], start)
            stats.pop("affected")
            rows.append(dict(policy=name, period=period, **stats))
    summary = pd.DataFrame(rows)
    groups = breakdown(data)
    summary.to_csv(OUT/"h56-impact.csv", index=False)
    groups.to_csv(OUT/"h56-coverage.csv", index=False)
    print(groups.round(4).to_string(index=False))
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
