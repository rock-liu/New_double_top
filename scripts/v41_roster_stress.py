"""H63. Attribute fixed H51 results by the later frozen roster."""
import pandas as pd
import numpy as np
from scripts.v41_h51_paper import BASE
from scripts.v41_stop_stress import adjust, original, reprice, shock, metrics, BEGIN, CUT, OUT, KEY


def main():
    roster = set(pd.read_csv(BASE/"seed.csv").symbol)
    book = original()
    stops = pd.read_csv(OUT/"h56-stops.csv", parse_dates=["entry"], float_precision="round_trip")
    stops["adverse"] = adjust(stops)
    panel = book.merge(stops[KEY+["adverse"]], on=KEY, how="left", validate="1:1")
    if len(roster) != 521 or not panel.adverse.notna().eq(panel.reason.eq("stop")).all():
        raise ValueError("incomplete inputs")
    stressed = reprice(book, book["first"], panel.adverse.fillna(panel.price))
    small = pd.read_csv(OUT/"h54-post-trigger.csv", parse_dates=["entry"])
    stressed = shock(stressed.drop(columns="affected"), small[small.reason != "stop"])
    summary = []
    for period, start in [("full",BEGIN),("later",CUT)]:
        for policy, data in [("base",book),("stress",stressed)]:
            for group, selected in [("all",data),("in_roster",data[data.symbol.isin(roster)]),
                                    ("outside",data[~data.symbol.isin(roster)])]:
                d = selected[selected.entry>=start]
                summary.append(dict(period=period,policy=policy,group=group,
                                    **metrics(d,start),usd=(d.r*d.risk).sum()))
    result = pd.DataFrame(summary)
    np.testing.assert_allclose(result[result.group=="all"].usd,
        result[result.group!="all"].groupby(["period","policy"],sort=False).usd.sum())
    result.to_csv(OUT/"h63-roster.csv", index=False)
    print(result[["period","policy","group","n","mean","lo","dd","mc25","usd"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()

