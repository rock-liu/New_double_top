"""H59. Separate point-in-time audit of H51 quantities using public exchange information."""
import argparse
from decimal import Decimal as D
from hashlib import sha256
import json
from math import lcm
from io import StringIO
import pandas as pd
from scripts.v4_data import public
from scripts.v41_h51_paper import BASE, FILES, LOCK, OUT, chain, digest, spec, verify_rules, write_once

DIR = OUT / "h59-grid"
SEEDS = BASE / "seed.csv"
SOURCE = "https://fapi.binance.com/fapi/v1/exchangeInfo"
COLS = ["symbol", "status", "contract", "quote", "market", "control",
        "tick", "min_px", "max_px", "notional", "m_min", "m_max", "m_step", "l_min", "l_max", "l_step"]


def extract(row):
    filters = {f["filterType"]: f for f in row["filters"]}
    if len(filters) != len(row["filters"]):
        raise ValueError("duplicate filter")
    px = filters["PRICE_FILTER"]
    result = dict(symbol=row["symbol"], status=row["status"], contract=row["contractType"],
                  quote=row["quoteAsset"], market=int("MARKET" in row["orderTypes"]),
                  control=filters.get("POSITION_RISK_CONTROL", {}).get("positionControlSide", "UNKNOWN"),
                  tick=px["tickSize"], min_px=px["minPrice"], max_px=px["maxPrice"],
                  notional=filters["MIN_NOTIONAL"]["notional"])
    for key, label in [("m", "MARKET_LOT_SIZE"), ("l", "LOT_SIZE")]:
        lot = filters[label]
        for suffix, field in [("min", "minQty"), ("max", "maxQty"), ("step", "stepSize")]:
            result[key+"_"+suffix] = lot[field]
    return result


def inspect(order, rule):
    if rule["status"] == "ABSENT":
        return dict(result="absent")
    size, price, peak = [D(str(order[s])) for s in ["quantity", "first", "peak"]]
    vals = {k: D(str(rule[k])) for k in COLS[6:]}
    if any(not n.is_finite() or n <= 0 for n in [size, price, peak, *vals.values()]):
        raise ValueError("unsupported or invalid grid")
    steps = [vals["m_step"], vals["l_step"]]
    unit = 10**max(0, *[-v.as_tuple().exponent for v in steps])
    step = D(lcm(*(int(v*unit) for v in steps))) / D(unit)
    if any(vals[k+"_min"] % vals[k+"_step"] for k in ["l", "m"]):
        raise ValueError("nonzero lot offset")
    qty = (size//step)*step
    flags = []
    if (rule["status"] != "TRADING" or rule["quote"] != "USDT"
            or rule["contract"] != "PERPETUAL" or str(rule["market"]) != "1"):
        flags.append("status")
    if rule["control"] != "NONE":
        flags.append("control_review")
    if any(not vals[k+"_min"] <= qty <= vals[k+"_max"] for k in ["m", "l"]):
        flags.append("lot")
    if qty * price < vals["notional"]:
        flags.append("notional_proxy")
    for k, value in [("initial", peak*D("1.01")), ("moved", peak*D(".95"))]:
        if not vals["min_px"] <= value <= vals["max_px"] or (value-vals["min_px"]) % vals["tick"]:
            flags.append(k+"_grid")
    return dict(result="|".join(flags) or "observed", aligned=str(qty),
                reduced=qty<size, notional_proxy=str(qty*price))


def load_chain(roster):
    prior, last = None, None
    history = []
    for path in sorted(DIR.glob("snapshot-*.json")):
        meta = json.loads(path.read_text())
        at = pd.Timestamp(meta["observed_at"])
        if (at.tzinfo is None or meta["previous"] != prior or (last is not None and at <= last)
                or meta["source"] != SOURCE or meta["seed"] != digest(SEEDS)
                or meta["arm"] != digest(LOCK) or meta["live_orders"] is not False
                or path.name != f"snapshot-{at:%Y%m%d%H%M%S}.json"):
            raise ValueError("grid history changed")
        data = DIR / ("rules-" + meta["grid"] + ".csv")
        if digest(data) != meta["grid"]:
            raise ValueError("grid hash changed")
        table = pd.read_csv(data, dtype=str, keep_default_na=False)
        if list(table) != COLS or table.symbol.tolist() != roster:
            raise ValueError("incomplete contract roster")
        prior, last = digest(path), at
        history.append((at, prior, table.set_index("symbol")))
    return history


def capture(roster, history):
    raw = public("exchangeInfo")
    now = pd.Timestamp.now(tz="UTC")
    rows = raw["symbols"]
    mapping = {row["symbol"]: row for row in rows}
    if len(rows) != len(mapping) or (history and history[-1][0] >= now):
        raise ValueError("ambiguous exchange observation")
    rules = [extract(mapping[s]) if s in mapping else dict(symbol=s, status="ABSENT") for s in roster]
    text = pd.DataFrame(rules, columns=COLS).to_csv(index=False, lineterminator="\n")
    key = sha256(text.encode()).hexdigest()
    DIR.mkdir(exist_ok=True, parents=True)
    path = DIR / f"rules-{key}.csv"
    if not path.exists():
        with path.open("x", encoding="utf8", newline="") as f:
            f.write(text)
    if digest(path) != key:
        raise ValueError("grid content changed")
    meta = dict(source=SOURCE, observed_at=str(now), grid=key, seed=digest(SEEDS),
                arm=digest(LOCK), live_orders=False, previous=history[-1][1] if history else None,
                source_sha=sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    write_once(DIR / f"snapshot-{now:%Y%m%d%H%M%S}.json", meta)


def asof(history, decision):
    for at, key, table in reversed(history):
        if at < decision:
            return (key, table) if decision-at <= pd.Timedelta(days=1) else (None, None)
    return None, None


def main(refresh):
    verify_rules()
    if json.loads(LOCK.read_text())["rules"] != spec():
        raise ValueError("frozen H51 dependencies changed")
    _, record = chain(sorted(FILES.glob("*.json")))
    roster = sorted(pd.read_csv(SEEDS).symbol)
    if len(set(roster)) != 521 or len(roster) != 521:
        raise ValueError("bad seed")
    history = load_chain(roster)
    if refresh:
        capture(roster, history)
        history = load_chain(roster)
    if not history:
        raise ValueError("no observations")
    results = []
    for mode, book in record["books"].items():
        for row in book["entries"]:
            symbol = row["symbol"]
            key, table = asof(history, pd.Timestamp(row["decision"]))
            diag = dict(result="no_prior_snapshot") if key is None else inspect(row, table.loc[symbol])
            results.append(dict(mode=mode, symbol=symbol, decision=row["decision"], source=key, **diag))
    if results:
        report = DIR / ("audit-" + pd.Timestamp(record["cutoff"]).strftime("%Y%m%d%H") + ".json")
        if report.exists():
            if json.loads(report.read_text()) != results:
                raise ValueError("prior audit changed")
        else:
            write_once(report, results)
    at, _, table = history[-1]
    print(at, table.status.value_counts().to_dict(), table.control.value_counts().to_dict(),
          "entries across two books", len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    main(parser.parse_args().capture)
