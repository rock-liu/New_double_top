"""Generate reproducible, chronologically stratified trade case books."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scripts.v37_local import CACHE, OUT, STEP


def candles(ax,bars,width):
    x=md.date2num(bars.index.to_pydatetime())
    colors=np.where(bars.close>=bars.open,"#16846c","#cc504f")
    ax.vlines(x,bars.low,bars.high,colors=colors,linewidth=.85)
    for xx,op,cl,col in zip(x,bars.open,bars.close,colors):
        ax.add_patch(Rectangle((xx-width/2,min(op,cl)),width,abs(cl-op),color=col))
    loc=md.AutoDateLocator(minticks=3,maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(md.ConciseDateFormatter(loc))
    ax.grid(alpha=.16)


def main():
    trades=pd.read_csv(OUT/"v37_proxy.csv",parse_dates=["pump","pullback","entry_time","exit_time","tp1_time"])
    cases=[]
    for label,group in (("profit",trades[trades.net_r>0]),("loss",trades[trades.net_r<0])):
        group=group.sort_values(["entry_time","symbol"])
        picks=group.iloc[np.linspace(0,len(group)-1,min(20,len(group)),dtype=int)]
        folder=OUT/label
        folder.mkdir(exist_ok=True)
        with PdfPages(OUT/(label+".pdf")) as pdf:
            for num,t in enumerate(picks.itertuples(),1):
                data=pd.read_parquet(CACHE/t.symbol/"15m.parquet").set_index("ts").sort_index()
                fig,axes=plt.subplots(2,1,figsize=(12,7),layout="constrained")
                fig.suptitle(f"{num:02}  {t.symbol}   |   V3.7 trade-price proxy   |   {t.net_r:+.2f} R   |   {t.reason}")
                context=data.loc[t.pump-pd.Timedelta(days=9):t.exit_time+4*STEP]
                bars=context.resample("4h").agg(dict(open="first",high="max",low="min",close="last")).dropna()
                candles(axes[0],bars,.12)
                for time,name in ((t.pump,"pump bar"),(t.pullback,"pullback bar"),(t.entry_time,"entry")):
                    axes[0].axvline(time,ls=":",label=name,color={"pump bar":"#8448a0","pullback bar":"#158572","entry":"#305aa0"}[name])
                axes[0].set_title("4H context   |   UTC")
                bars=data.loc[t.entry_time-32*STEP:t.exit_time+8*STEP]
                candles(axes[1],bars,.007)
                for val,col,name in ((t.stop,"#a23232","initial stop"),(t.tp1,"#377746","TP1"),(t.tp2,"#659341","TP2")):
                    axes[1].axhline(val,c=col,ls="--",lw=.8,label=name)
                axes[1].scatter(t.entry_time,t.entry,marker="v",color="#253d9e",label="short",zorder=4)
                if pd.notna(t.tp1_time):
                    axes[1].scatter(t.tp1_time,t.tp1,marker="D",color="#377746",label="half exit",zorder=4)
                axes[1].scatter(t.exit_time,t.exit_price,marker="X",color="black",label="final exit",zorder=4)
                axes[1].set_title(f"15M execution   |   Entry {t.entry_time:%Y-%m-%d %H:%M} UTC")
                for ax in axes:
                    ax.legend(loc="upper left",ncol=6,fontsize=8)
                name=f"{num:02}_{t.symbol}.png"
                fig.savefig(folder/name,dpi=115)
                pdf.savefig(fig)
                plt.close(fig)
                cases.append(dict(group=label,file=f"{label}/{name}",symbol=t.symbol,entry_time=t.entry_time,net_r=t.net_r))
    pd.DataFrame(cases).to_csv(OUT/"examples.csv",index=False)


if __name__=="__main__":
    main()
