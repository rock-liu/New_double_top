"""数据层：S3 归档枚举 → 月档 zip → 校验 → parquet 缓存。

只碰公开数据：data.binance.vision（月档 klines）与 fapi（资金费、补缺）。
"""
from __future__ import annotations

import io
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

S3_HOST = "https://s3-ap-northeast-1.amazonaws.com"
S3_BUCKET = "data.binance.vision"
S3_PREFIX = "data/futures/um/monthly/klines"

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"

KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]
OUT_COLS = ["open", "high", "low", "close", "volume", "quote_volume"]

_UA = {"User-Agent": "dtbacktest/0.1 (+offline research)"}


# --------------------------------------------------------------------------- #
# S3 列举
# --------------------------------------------------------------------------- #
def _get(url: str, retries: int = 4, timeout: float = 60.0) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:  # 404 直接上抛，由调用方判定
            if exc.code == 404:
                raise
            last = exc
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"GET failed: {url}") from last


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _list_once(prefix: str, marker: str | None, delimiter: str | None) -> tuple[list[str], list[str], str | None]:
    url = f"{S3_HOST}/{S3_BUCKET}?prefix={urllib.request.quote(prefix)}"
    if delimiter:
        url += f"&delimiter={urllib.request.quote(delimiter)}"
    if marker:
        url += f"&marker={urllib.request.quote(marker)}"
    root = ET.fromstring(_get(url))
    prefixes: list[str] = []
    keys: list[str] = []
    truncated = False
    next_marker: str | None = None
    for el in root:
        name = _local(el.tag)
        if name == "IsTruncated":
            truncated = (el.text or "").strip().lower() == "true"
        elif name == "NextMarker":
            next_marker = (el.text or "").strip() or None
        elif name == "CommonPrefixes":
            for child in el:
                if _local(child.tag) == "Prefix":
                    prefixes.append((child.text or "").strip())
        elif name == "Contents":
            for child in el:
                if _local(child.tag) == "Key":
                    keys.append((child.text or "").strip())
    return prefixes, keys, (next_marker if truncated else None)


def _list_all(prefix: str, delimiter: str | None = None) -> tuple[list[str], list[str]]:
    prefixes: list[str] = []
    keys: list[str] = []
    marker: str | None = None
    while True:
        p, k, marker = _list_once(prefix, marker, delimiter)
        prefixes += p
        keys += k
        if not marker:
            break
    return prefixes, keys


def list_symbols(force: bool = False) -> list[str]:
    """历史上出现过月档的所有合约目录（含已下架），按字典序。"""
    cache = ROOT / "data" / "symbols.json"
    if cache.exists() and not force:
        import json

        return json.loads(cache.read_text(encoding="utf-8"))
    prefixes, _ = _list_all(f"{S3_PREFIX}/", delimiter="/")
    symbols = sorted({p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes if p.rstrip("/")})
    cache.parent.mkdir(parents=True, exist_ok=True)
    import json

    cache.write_text(json.dumps(symbols, ensure_ascii=False, indent=0), encoding="utf-8")
    return symbols


def list_months(symbol: str, interval: str = "4h") -> list[str]:
    """该 symbol 下有指定周期月档的月份，形如 '2024-03'。"""
    prefix = f"{S3_PREFIX}/{symbol}/{interval}/"
    _, keys = _list_all(prefix)
    months = []
    for key in keys:
        if not key.endswith(".zip") or ".CHECKSUM" in key:
            continue
        stem = key.rsplit("/", 1)[-1]
        parts = stem.split("-")
        if len(parts) >= 4:
            months.append(f"{parts[-2]}-{parts[-1].replace('.zip', '')}")
    return sorted(set(months))


# --------------------------------------------------------------------------- #
# 月档解析
# --------------------------------------------------------------------------- #
def _parse_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        data = zf.read(name)
    head = data[:200].decode("utf-8", "ignore").lstrip("\ufeff")
    has_header = "open_time" in head.split("\n")[0] or "open_time" in head
    df = pd.read_csv(
        io.BytesIO(data),
        header=0 if has_header else None,
        names=None if has_header else KLINE_COLS,
    )
    if not has_header:
        df.columns = KLINE_COLS
    return df


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 时间戳可能是毫秒或微秒（2025 起部分数据集改为微秒）
    ts = df["open_time"].astype("int64")
    unit = "us" if ts.max() > 1e14 else "ms"
    df["ts"] = pd.to_datetime(ts, unit=unit, utc=True)
    for col in OUT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df = df[["ts", *OUT_COLS]].dropna(subset=["open", "high", "low", "close"])
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def month_url(symbol: str, month: str, interval: str = "4h") -> str:
    return f"{S3_HOST}/{S3_BUCKET}/{S3_PREFIX}/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"


def fetch_month(symbol: str, month: str, interval: str = "4h") -> pd.DataFrame:
    return _normalize(_parse_zip(_get(month_url(symbol, month, interval))))


def cache_path(symbol: str, interval: str = "4h") -> Path:
    return CACHE_DIR / symbol / f"{interval}.parquet"


def ensure(symbol: str, start: str, end: str, months: list[str] | None = None,
           interval: str = "4h") -> pd.DataFrame:
    """保证 symbol 在 [start, end] 的 4h 数据已落盘，返回切片后的 DataFrame。

    月档清单会缓存到 `data/cache/{SYMBOL}/months.json`：否则每调一次 ensure 就要打一次
    S3 LIST，全池 867 个币在串行路径上会白等近十分钟（P1 实测）。
    """
    path = cache_path(symbol, interval)
    meta_path = path.parent / f"months-{interval}.json"
    if path.exists():
        df = pd.read_parquet(path)
    else:
        df = pd.DataFrame(columns=["ts", *OUT_COLS])
        df["ts"] = pd.to_datetime(df["ts"], utc=True)

    want = months
    if want is None:
        lo, hi = start[:7], end[:7]
        cached = None
        if meta_path.exists():
            import json

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("listed_for") == [lo, hi]:
                cached = meta["months"]
        if cached is not None:
            want = [m for m in cached if lo <= m <= hi]
        else:
            want = [m for m in list_months(symbol, interval) if lo <= m <= hi]
            import json

            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(
                json.dumps({"listed_for": [lo, hi], "months": want}), encoding="utf-8"
            )

    have = set(df["ts"].dt.strftime("%Y-%m").unique()) if len(df) else set()
    missing = [m for m in want if m not in have]

    if missing:
        frames = []
        for month in missing:
            try:
                frames.append(fetch_month(symbol, month, interval))
            except urllib.error.HTTPError:
                continue
        if frames:
            df = pd.concat([df, *frames], ignore_index=True)
            df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)

    mask = (df["ts"] >= pd.Timestamp(start, tz="UTC")) & (df["ts"] < pd.Timestamp(end, tz="UTC"))
    return df.loc[mask].reset_index(drop=True)


def ensure_many(symbols: list[str], start: str, end: str, workers: int = 8) -> dict[str, str]:
    """批量落盘，返回 {symbol: 状态}。单币失败不影响其它。"""
    def one(sym: str) -> tuple[str, str]:
        try:
            df = ensure(sym, start, end)
            return sym, f"ok:{len(df)}"
        except Exception as exc:  # noqa: BLE001
            return sym, f"err:{type(exc).__name__}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, symbols))


def load_panel(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """从缓存读出一批 symbol，返回 {symbol: df(index=ts, 列=OHLCV+qav)}。"""
    out: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = ensure(sym, start, end)
        if len(df) < 100:
            continue
        out[sym] = df.set_index("ts")
    return out


def load_filters(force: bool = False) -> dict[str, dict]:
    """交易所下单约束：stepSize / minQty / minNotional / tickSize。

    没有这些，"0.5×权益"的仓位在小权益路径上会被算成不存在的下单量。已下架合约不在
    exchangeInfo 里，调用方要按保守默认值兜底。
    """
    cache = ROOT / "data" / "filters.json"
    if cache.exists() and not force:
        import json

        return json.loads(cache.read_text(encoding="utf-8"))

    import json

    raw = _get("https://fapi.binance.com/fapi/v1/exchangeInfo")
    info = json.loads(raw)
    out: dict[str, dict] = {}
    for sym in info.get("symbols", []):
        name = sym.get("symbol", "")
        if not name.endswith("USDT"):
            continue
        entry = {"step": 0.001, "tick": 1e-8, "min_qty": 0.0, "min_notional": 5.0}
        for f in sym.get("filters", []):
            ftype = f.get("filterType")
            if ftype == "LOT_SIZE":
                entry["step"] = float(f.get("stepSize", entry["step"]))
                entry["min_qty"] = float(f.get("minQty", 0.0))
            elif ftype == "PRICE_FILTER":
                entry["tick"] = float(f.get("tickSize", entry["tick"]))
            elif ftype == "MIN_NOTIONAL":
                entry["min_notional"] = float(f.get("notional", entry["min_notional"]))
        out[name] = entry
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def funding(symbol: str, start: str, end: str, force: bool = False) -> pd.Series:
    """历史资金费率（8h 结算点）。index=结算时刻 UTC，value=费率（正=多头付空头）。

    v1 只把"Funding 8h"印在报告上，实际没扣；v2 按币安真实值计入。
    """
    import json

    lo = pd.Timestamp(start, tz="UTC")
    hi = pd.Timestamp(end, tz="UTC")
    cache = CACHE_DIR / symbol / "funding.parquet"
    if cache.exists() and not force:
        s = pd.read_parquet(cache)["rate"]
        s.index = pd.to_datetime(s.index, utc=True)
        if len(s) and s.index.min() <= lo and s.index.max() >= hi - pd.Timedelta(hours=8):
            return s[(s.index >= lo) & (s.index <= hi)]

    out = []
    cursor = lo
    while cursor < hi:
        url = (
            "https://fapi.binance.com/fapi/v1/fundingRate"
            f"?symbol={symbol}&startTime={int(cursor.timestamp() * 1000)}"
            f"&endTime={int(hi.timestamp() * 1000)}&limit=1000"
        )
        try:
            rows = json.loads(_get(url))
        except Exception:  # noqa: BLE001
            break
        if not rows:
            break
        out.extend(rows)
        last = pd.Timestamp(rows[-1]["fundingTime"], unit="ms", tz="UTC")
        if last <= cursor or len(rows) < 1000:
            break
        cursor = last + pd.Timedelta(hours=8)

    idx = pd.to_datetime([r["fundingTime"] for r in out], unit="ms", utc=True)
    s = pd.Series([float(r["fundingRate"]) for r in out], index=idx, name="rate").sort_index()
    s = s[~s.index.duplicated()]
    if len(s):
        cache.parent.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_parquet(cache)
    return s[(s.index >= lo) & (s.index <= hi)]
