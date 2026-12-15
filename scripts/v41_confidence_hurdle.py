"""H99. Arithmetic sensitivity of the historical confidence and mean hurdles."""
from math import ceil
import pandas as pd
from scripts.v41_metrics import OUT


def main():
    data=pd.read_csv(OUT/"h98-preflight-execution.csv")
    later=data[data.period.eq("later")].copy()
    rows=[]
    for t in later.itertuples():
        half=(t.hi-t.lo)/2
        rows.append(dict(arm=t.arm,n=t.n,mean=t.mean,half_width=half,
                         add_r_for_mean=.15-t.mean,
                         add_r_for_positive_lower=half-t.mean,
                         n_at_observed_mean=ceil(t.n*(half/t.mean)**2),
                         n_at_target_mean=ceil(t.n*(half/.15)**2),
                         lower_at_100_if_mean_target=.15-half*(t.n/100)**.5))
    output=pd.DataFrame(rows)
    output.to_csv(OUT/"h99-confidence-hurdle.csv",index=False)
    print(output.round(5).to_string(index=False))


if __name__=="__main__":
    main()

