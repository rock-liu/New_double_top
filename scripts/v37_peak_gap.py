"""Compare peak-spacing limits on the same local tape and portfolio model."""
from collections import defaultdict
import pandas as pd
from dtbacktest import universe
from scripts import v37_local as proxy
from scripts.version_audit import account, measure, segments

OUT = proxy.ROOT / "runs/v37-peak-gap"


def main():
    variants = {label: pd.Timedelta(days=days) if days else None
                for label, days in (("unlimited", 0), ("3d", 3), ("5d", 5), ("7d", 7))}
    candidates = defaultdict(list)
    unfinished = defaultdict(int)
    symbols = universe.select_universe([p.parent.name for p in proxy.CACHE.glob("*/15m.parquet")])
    for symbol in symbols:
        folder = proxy.CACHE / symbol
        funding = folder / "funding.parquet"
        rates = (pd.read_parquet(funding).rate if funding.exists()
                 else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
        for tape in segments(folder / "15m.parquet", proxy.STEP):
            if len(tape) < 51*16:
                continue
            for label, gap in variants.items():
                rows, _, censored = proxy.replay(symbol, tape, rates, max_peak_gap=gap, include_baseline=False)
                candidates[label].extend(rows)
                unfinished[label] += censored
    OUT.mkdir(parents=True, exist_ok=True)
    summary = []
    table = universe.top_mcap_by_quarter(universe.load_mcap_table())
    for label, rows in candidates.items():
        trades = pd.DataFrame(rows)
        inputs = [(t.entry_time, t.exit_time+proxy.STEP, t.symbol, t.net_r,
                   (t.stop-t.entry)/t.entry, 0.) for t in trades.itertuples()]
        ledger = account(inputs, "V3.7", table)
        trades.to_csv(OUT / f"{label}_signals.csv", index=False)
        ledger.to_csv(OUT / f"{label}_executions.csv", index=False)
        summary.append(dict(limit=label, signals=len(rows), unfinished=unfinished[label], **measure(ledger)))
    report = pd.DataFrame(summary).set_index("limit").loc[list(variants)]
    report.to_csv(OUT / "summary.csv")
    print(report.round(4).to_string())


if __name__ == "__main__":
    main()
