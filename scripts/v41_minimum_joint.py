"""H114. Apply H57 decision-time minimum to joint risk with execution feedback."""
from scripts.v41_hour_capacity import inputs, scenario, pd, OUT, BEGIN, CUT, summarize


def main():
    g, table, caps, joint = inputs()
    rows = []
    for mode in ("h51","h57"):
        (a,_,s),(b,_,t) = [scenario(g,table,caps,double,mode=mode,**joint) for double in (False,True)]
        for period,start in [("full",BEGIN),("later",CUT)]:
            x = a[a.entry>=start]
            q = x.risk/x.unit
            small = (q*x.confirm_close<5).sum()
            if mode=="h57" and small:
                raise ValueError("floor violated")
            rows.append(dict(mode=mode,period=period,short_full=s,double_short_full=t,
                             below_decision=small,below_open=(q*x["first"]<5).sum(),
                             **summarize(a,b,start)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/"h114-minimum.csv",index=False)
    print(result[["mode","period","n","mean","lo","dd","stress_mean","usd","short_full",
                  "below_decision","below_open"]].to_string(index=False))


if __name__=="__main__":
    main()
