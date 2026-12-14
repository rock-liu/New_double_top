"""H55. Last pre-execution public 1% depth snapshots for the six H51 volume exceptions."""
from hashlib import sha256
from io import BytesIO
from urllib.parse import quote
from urllib.error import HTTPError
import numpy as np
import pandas as pd
from scripts.v41_after_trigger import selected, collect, CACHE, OUT
from scripts.v41_tape_panel import store


def archive(sym, day):
    folder = CACHE / "h55-depth"
    folder.mkdir(parents=True, exist_ok=True)
    filename = f"{sym}-bookDepth-{day}.zip"
    path = folder / filename
    checksum = path.with_suffix(".sha")
    if path.exists() and checksum.exists():
        data, digest = path.read_bytes(), checksum.read_text()
    else:
        url = quote(f"{store.S3_HOST}/{store.S3_BUCKET}/data/futures/um/daily/bookDepth/{sym}/{filename}",
                    safe=":/")
        digest = store._get(url + ".CHECKSUM", retries=2, timeout=18).decode().split()[0]
        data = store._get(url, retries=2, timeout=30)
        if sha256(data).hexdigest() != digest:
            raise ValueError("unexpected depth checksum")
        path.write_bytes(data)
        checksum.write_text(digest)
    if sha256(data).hexdigest() != digest:
        raise ValueError("invalid depth archive")
    d = pd.read_csv(BytesIO(data), compression="zip", float_precision="round_trip")
    if list(d) != ["timestamp", "percentage", "depth", "notional"]:
        raise ValueError("depth schema")
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True)
    if not (d.timestamp.dt.date == day).all():
        raise ValueError("wrong day")
    return d, digest


def snapshot(depth, stamp, side, qty):
    if side not in ("sell", "buy") or not np.isfinite(qty) or qty <= 0:
        raise ValueError("invalid order")
    ts = depth.loc[depth.timestamp < stamp, "timestamp"].max()
    if pd.isna(ts) or stamp - ts > pd.Timedelta(seconds=60):
        return dict(status="unavailable")
    g = depth[depth.timestamp == ts].set_index("percentage")
    meta = dict(snapshot=ts, age_s=(stamp-ts).total_seconds())
    if not g.index.is_unique or -1 not in g.index or 1 not in g.index:
        return dict(status="missing_or_duplicate_level", **meta)
    for sign in [-1, 1]:
        levels = g.loc[g.index * sign > 0, ["depth", "notional"]].sort_index(ascending=sign == 1)
        if (not np.isfinite(levels.values).all() or (levels < 0).any().any()
                or (levels.diff() < -1e-8).any().any()):
            return dict(status="invalid_ladder", **meta)
    if (g.loc[[-1, 1], ["depth", "notional"]] <= 0).any().any():
        return dict(status="empty_side", **meta)
    bid = g.at[-1, "notional"] / g.at[-1, "depth"]
    ask = g.at[1, "notional"] / g.at[1, "depth"]
    meta.update(bid_mean=bid, ask_mean=ask)
    if bid >= ask:
        return dict(status="crossed_means", **meta)
    volume = g.at[-1 if side == "sell" else 1, "depth"]
    return dict(status="observed", **meta, depth=volume, fraction=qty / volume, covered=qty <= volume)


def inspect(t):
    metadata = dict(symbol=t.symbol, stamp=t.stamp, side=t.side, qty=t.quantity, price=t.price)
    try:
        depth, digest = archive(t.symbol, t.stamp.date())
    except HTTPError as e:
        if e.code != 404:
            raise
        return dict(**metadata, status="missing_file")
    return dict(**metadata, sha256=digest, **snapshot(depth, t.stamp, t.side, t.quantity))


if __name__ == "__main__":
    data = selected()
    result = pd.DataFrame(collect(data[data.above_direction], inspect)).sort_values("stamp")
    if len(result) != 6:
        raise ValueError("incomplete selection")
    result.to_csv(OUT / "h55-depth.csv", index=False)
    print(result.drop(columns=["sha256"], errors="ignore").to_string(index=False))
