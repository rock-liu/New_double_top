"""H61: classify a previously announced futures termination without using future bars."""
from dataclasses import dataclass
import pandas as pd
from scripts.v41_h51_paper import BASE, BEGIN, OUT

SOURCE = "https://www.binance.com/en-AE/support/announcement/detail/a9b5f94d2f3b4c8c9acf1ce01aae75de"


@dataclass(frozen=True)
class Delisting:
    observed: pd.Timestamp
    entry_cutoff: pd.Timestamp
    settlement: pd.Timestamp

    def __post_init__(self):
        times = (self.observed, self.entry_cutoff, self.settlement)
        if any(t.tzinfo is None for t in times) or not self.observed < self.entry_cutoff < self.settlement:
            raise ValueError("invalid delisting timeline")

    def entry_allowed(self, decision, execution):
        if decision > execution:
            raise ValueError("execution precedes decision")
        return decision <= self.observed or execution < self.entry_cutoff

    def pending_release(self, decision, expiry):
        if decision <= self.observed:
            raise ValueError("announcement unavailable at snapshot")
        if expiry <= decision:
            raise ValueError("invalid pending interval")
        return max(decision, min(expiry, self.entry_cutoff))

    def position_action(self, now, official_price=None):
        if now < self.settlement:
            return "hold"
        if official_price is None:
            return "unpriced_settlement"
        if not 0 < official_price < float("inf"):
            raise ValueError("invalid settlement price")
        return "settle"


def main():
    # Conservative availability bound for retrospective classification of the public notice.
    # This is not a record of when the forward runner first ingested it.
    event = Delisting(pd.Timestamp("2026-12-09", tz="UTC"),
                      pd.Timestamp("2026-12-14 08:30", tz="UTC"),
                      pd.Timestamp("2026-12-14 09:00", tz="UTC"))
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    affected = sorted(roster.intersection({"GLMRUSDT", "GNSUSDT", "HEIUSDT", "MOVRUSDT"}))
    if affected != ["HEIUSDT", "MOVRUSDT"]:
        raise ValueError("unexpected frozen roster")
    rows = [dict(symbol=symbol, source=SOURCE, public_by=event.observed,
                 entry_cutoff=event.entry_cutoff, scheduled_settlement=event.settlement,
                 paper_start=BEGIN, entry_allowed=event.entry_allowed(BEGIN, BEGIN),
                 status_at_start=event.position_action(BEGIN),
                 price_verified=False) for symbol in affected]
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"h61-delisting.csv", index=False)
    print(table.drop(columns="source").to_string(index=False))


if __name__ == "__main__":
    main()

