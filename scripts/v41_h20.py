"""H20 fixed research arm. No trading API. Historical evaluation only."""
import pandas as pd
from scripts.v41_execution_sensitivity import score, OUT, CACHE, BEGIN, END
from scripts.v41_continuous_capacity import audit


def ranks(path,begin,end,extra=()):
    """Quarter-end rankings used from 00 UTC on day two of next quarter."""
    frame = pd.concat([pd.read_csv(p,parse_dates=["date","snapshot"]) for p in (path,*extra)])
    table = {}
    for date,g in frame.groupby("date"):
        if (not date.is_quarter_start or date!=date.normalize()
                or not g.snapshot.eq(date-pd.Timedelta(days=1)).all()
                or sorted(g["rank"])!=list(range(1,21)) or g.base.nunique()!=20):
            raise ValueError("invalid historical rank table")
        table[date.tz_localize("UTC")+pd.Timedelta(days=1)] = set(g.base.str.upper())
    day = pd.Timedelta(days=1)
    first = max(BEGIN,pd.offsets.QuarterBegin(startingMonth=1).rollback(begin.normalize()-day))
    for date in pd.date_range(first,end-day,freq="QS"):
        if date+day not in table:
            raise ValueError(f"missing quarterly ranks {date}")
    return table


def main():
    d = pd.read_parquet(CACHE/"strict-standing.parquet")
    table = ranks(OUT/"historical-ranks.csv",BEGIN,END)
    if min(table)>d.placed.min():
        raise ValueError("no rank at first order")
    book = score(d,table,"h20")
    audit(book,"h20")


if __name__=="__main__":
    main()
