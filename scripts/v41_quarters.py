"""Isolated historical market cap snapshots. No edits to the locked universe."""
from concurrent.futures import ThreadPoolExecutor
import re
import pandas as pd
from dtbacktest import store
from scripts.v41_metrics import CACHE, OUT


def parse(html, day):
    title = re.search(r"<title[^>]*>(.*?)</title>",html)
    if not title or not re.search(fr" - 0?{day.day} {day:%B %Y} \|",title.group(1)):
        raise ValueError("snapshot date mismatch")
    symbols = []
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>",html,re.S):
        symbol = re.search(r'<a [^>]*class="cmc-table__column-name--symbol[^"]*"[^>]*>([^<]+)</a>',row)
        if not symbol:
            continue
        fields = re.sub(r"<[^>]+>"," ",row).split()
        if int(fields[0])!=len(symbols)+1 or "$" not in row:
            raise ValueError("missing rank or capitalization")
        symbols.append(symbol.group(1))
        if len(symbols)==20:
            break
    if len(set(symbols))!=20:
        raise ValueError("incomplete top 20")
    return symbols


def snapshot(quarter):
    day = quarter-pd.Timedelta(days=1)
    url = f"https://coinmarketcap.com/historical/{day:%Y%m%d}/"
    path = CACHE/f"cmc-{day:%Y%m%d}.html"
    html = path.read_text(encoding="utf8") if path.exists() else store._get(url,retries=3,timeout=20).decode()
    symbols = parse(html,day)
    if not path.exists():
        path.write_text(html,encoding="utf8")
    return [dict(date=quarter.date(),rank=i,base=s,snapshot=day.date(),source=url)
            for i,s in enumerate(symbols,1)]


def main():
    quarters = pd.date_range("2020-01-01","2022-10-01",freq="QS")
    with ThreadPoolExecutor(3) as pool:
        rows = [r for group in pool.map(snapshot,quarters) for r in group]
    pd.DataFrame(rows).to_csv(OUT/"early-top20.csv",index=False)
    print(len(rows), "ranks")


if __name__=="__main__":
    main()
