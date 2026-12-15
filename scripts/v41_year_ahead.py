"""H101. Year-ahead selection diagnostic with a full calendar-year embargo."""
import pandas as pd
from scripts.v41_metrics import OUT


def main():
    annual=pd.read_csv(OUT/"h100-annual.csv").query("period == 'full'").copy()
    annual["total_r"]=annual.n*annual["mean"]
    rows=[]
    for year in sorted(annual.year.unique()):
        if year<2023:
            continue
        train=annual[annual.year.le(year-2)].groupby("arm").agg(n=("n","sum"),r=("total_r","sum"))
        if set(train.index)!={"standard","joint"} or train.n.min()<30:
            raise ValueError("insufficient training observations")
        choice=(train.r/train.n).idxmax()
        lookup=annual[annual.year.eq(year)].set_index("arm")
        selected=lookup.loc[choice]
        rows.append(dict(year=year,train_through=year-2,selection=choice,n=selected.n,
                         net=selected["mean"],double_n=selected.double_n,double_mean=selected.double_mean,
                         standard_n=lookup.at["standard","n"],standard=lookup.at["standard","mean"],
                         joint_n=lookup.at["joint","n"],joint=lookup.at["joint","mean"]))
    out=pd.DataFrame(rows)
    print(out.round(5).to_string(index=False))
    for n,r in [("n","net"),("standard_n","standard"),("joint_n","joint")]:
        print(r,out[n].sum(),(out[n]*out[r]).sum()/out[n].sum())
    out.to_csv(OUT/"h101-year-ahead.csv",index=False)


if __name__ == "__main__":
    main()

