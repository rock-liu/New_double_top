"""H50. Audit market prices, volume and planned versus stop-distance exposure."""
import sys
import numpy as np
import pandas as pd
from scripts.v41_confirmed_costs import review
from scripts.v41_market_capacity import load_book,MIN,OUT


def exposure(book):
    b = book.copy()
    b["decision"] = pd.to_datetime(b.placed,utc=True)
    if not (b.entry-b.decision).eq(MIN).all() or not b.exit.is_monotonic_increasing:
        raise ValueError("invalid ledger clock")
    b["ratio"] = ((1.01*b.peak-b["first"])/b.get("unit",.06*b.peak)).clip(lower=0)
    b["distance_risk"] = b.risk*b.ratio
    stamps = sorted(set(b.decision)|set(b.entry)|set(b.exit))
    rows = []
    settled = b.exit.array
    for stamp in stamps:
        i = settled.searchsorted(stamp,side="right")
        balance = b.balance.iloc[i-1] if i else 10000.
        active = b[(b.decision<=stamp)&(stamp<b.exit)]
        if active.empty:
            continue
        initial = active.distance_risk.where(active.entry<=stamp,active.risk)
        if active.symbol.duplicated().any() or len(active)>10:
            raise ValueError("slot violation")
        if (active.decision==stamp).any() and active.risk.sum()>balance*.025+1e-8:
            raise ValueError("overbooked at decision")
        rows.append(dict(at=stamp,n=len(active),plan=active.risk.sum()/balance,
            actual=initial.sum()/balance,single=initial.max()/balance))
    snapshots = pd.DataFrame(rows)
    return dict(n=len(b),above_one=int((b.ratio>1+1e-12).sum()),
        gap_past_stop=int(b.ratio.eq(0).sum()),max_r=b.ratio.max(),
        max_single=snapshots.single.max(),max_plan=snapshots.plan.max(),
        max_initial=snapshots.actual.max(),peak_at=snapshots.loc[snapshots.actual.idxmax(),"at"],
        min_net=b.r.min(),max_loss_usdt=-(b.r*b.risk).min())


def main():
    rows = []
    for name in ["h44","h48"]:
        prefix = "h50-"+name
        if "--reuse" not in sys.argv:
            review(name,name,prefix)
        d = load_book(name,name)
        volume = pd.read_csv(OUT/f"{prefix}-market-capacity.csv")
        if len(volume)!=2*len(d):
            raise ValueError("missing execution evidence")
        rows.append(dict(arm=name,**exposure(d),above_direction=volume.above_direction.sum(),
                         above_total=volume.above_total.sum()))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"h50-risk.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
