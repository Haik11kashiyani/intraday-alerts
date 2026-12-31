# Backtest of the "Sneaky Pivot" video strategy. Signals on 15-minute candles,
# entry and exits followed on 5-minute candles. Sells are the mirror image.
#   Lines: yesterday's high/low, plus the next older high above / low below.
#   1) strong red candle breaks yesterday's low (first break of the day)
#   2) "sneaky" candle with a long lower wick
#   3) during the next 15 minutes, buy when price crosses the sneaky candle's high
#   Stop below the sneaky low, target at an upper line. Exit the same day.
#
#   PERIOD=tune   2015-2021, all 4 variants. Pick one.
#   PERIOD=final  2022 onwards, only VARIANT. Run it ONCE.
import os
from datetime import timedelta
import numpy as np
import pandas as pd
import alerts as A
import backtest10 as B

# The video gives no numbers for these. They are fixed here BEFORE any testing.
BODY_MIN = 0.6      # strong red: body at least 60% of the candle
RANGE_ATR = 1.0     # strong red: candle at least 1 ATR tall
WICK_MIN = 0.5      # sneaky: lower wick at least 50% of the candle, and longer than the body
LOOKBACK = 20       # "next" high/low: searched in the 20 days before yesterday
STOP_BUFFER = 0.1   # stop this many ATRs below the sneaky low

# later/open = candle 1 is after 09:30, or is the opening candle. pdh/next = target line.
VARIANTS = ["later-pdh", "later-next", "open-pdh", "open-next"]


def bars15(a):
    """Group one stock's 5-minute candles into days of 15-minute candles."""
    days, atr, prev_close, last_day = [], None, None, None
    for i, (day, hhmm) in enumerate(zip(a["day"], a["hhmm"])):
        slot = (hhmm // 100 * 60 + hhmm % 100 - 555) // 15      # 0 = 09:15
        if day != last_day:
            days.append([])
            last_day = day
        bars = days[-1]
        if not bars or bars[-1]["slot"] != slot:
            bars.append(dict(slot=slot, at=i, end=i, o=a["o"][i], h=a["h"][i], l=a["l"][i], c=a["c"][i]))
        else:
            x = bars[-1]
            x.update(end=i, h=max(x["h"], a["h"][i]), l=min(x["l"], a["l"][i]), c=a["c"][i])
    for bars in days:
        for x in bars:
            x["atr"] = atr                  # ATR known BEFORE this candle
            tr = x["h"] - x["l"]
            if prev_close is not None:
                tr = max(tr, abs(x["h"] - prev_close), abs(x["l"] - prev_close))
            atr = tr if atr is None else atr + (tr - atr) / 14
            prev_close = x["c"]
    return days


def find_orders(days, a, side, symbol=""):
    """Every setup, with both possible targets. Only past candles are used."""
    highs = [max(x["h"] for x in d) for d in days]
    lows = [min(x["l"] for x in d) for d in days]
    orders = []
    for n in range(1, len(days)):
        bars, pdh, pdl = days[n], highs[n - 1], lows[n - 1]
        older = range(n - 2, max(n - 2 - LOOKBACK, -1), -1)
        next_high = next((highs[k] for k in older if highs[k] > pdh), None)
        next_low = next((lows[k] for k in older if lows[k] < pdl), None)
        if next_low is None:                # no lower line, so no buy zone
            continue
        for j in range(len(bars) - 2):
            one, two, three = bars[j], bars[j + 1], bars[j + 2]
            if one["l"] >= pdl:
                continue
            # this is the first candle of the day below the line: test it, then stop looking
            size, atr = one["h"] - one["l"], one["atr"]
            strong = (atr is not None and one["o"] >= pdl and one["c"] >= next_low and size > 0
                      and one["o"] - one["c"] >= BODY_MIN * size and size >= RANGE_ATR * atr)
            size2 = two["h"] - two["l"]
            wick = min(two["o"], two["c"]) - two["l"]
            sneaky = (size2 > 0 and two["l"] < pdl and two["c"] >= next_low
                      and wick >= WICK_MIN * size2 and wick >= abs(two["c"] - two["o"]))
            together = two["slot"] == one["slot"] + 1 and three["slot"] == two["slot"] + 1
            at = three["at"]
            if strong and sneaky and together and a["hhmm"][at] < A.LAST_ENTRY:
                orders.append(dict(symbol=symbol, side=side, at=at, end=three["end"], time=a["times"][at],
                                   first=one["slot"] == 0, entry=two["h"],
                                   stop=two["l"] - STOP_BUFFER * atr, pdh=pdh, next=next_high))
            break
    return orders


def follow(a, out, filled_at, fill, start=None):
    """Stop, target or 15:05 exit for a filled trade."""
    o, h, l, c, hhmm, day = (a[k] for k in ("o", "h", "l", "c", "hhmm", "day"))
    j = filled_at if start is None else start
    while j < len(c) and day[j] == day[filled_at]:
        if l[j] <= out["stop"]:             # stop and target in one candle: assume stop
            price = min(o[j], out["stop"]) if j > filled_at else out["stop"]
            return A.close(out, a, j, fill, price, "STOP")
        if j > filled_at and h[j] >= out["target"]:
            return A.close(out, a, j, fill, out["target"], "TARGET")
        if hhmm[j] >= A.SQUARE_OFF:
            return A.close(out, a, j, fill, c[j], "TIME")
        j += 1
    return A.close(out, a, j - 1, fill, c[j - 1], "TIME")


def size_of(entry, stop):
    return int(min(A.RISK_RS / (entry - stop), A.MAX_POSITION_RS / abs(entry)))


def resolve(a, order):
    """Stop-entry order that lives for one 15-minute candle."""
    entry, stop, target = order["entry"], order["stop"], order["target"]
    out = dict(order, qty=size_of(entry, stop), state="CANCELLED", exit_time=order["time"])
    if out["qty"] < 1:
        return out
    for j in range(order["at"], order["end"] + 1):
        out["exit_time"] = a["times"][j]
        if a["h"][j] > entry:
            fill = max(a["o"][j], entry)
            fill += abs(fill) * A.SLIPPAGE          # stop entries fill worse
            return out if fill >= target else follow(a, out, j, fill)
        if a["l"][j] <= stop:                       # setup failed before entry
            return out
    return out


def pick(orders, variant):
    """Apply one variant to the list of setups."""
    which, goal = variant.split("-")
    out = []
    for x in orders:
        target = x["pdh"] if goal == "pdh" else x["next"]
        if x["first"] != (which == "open"):
            continue
        if target is None or target <= x["entry"]:
            continue
        out.append(dict(x, target=target))
    return out


def random_control(cache, taken, seed=1):
    """Same stock, day, side, stop and target size, but a RANDOM entry time. Only times after
    the setup appeared, otherwise the random trades would sit in front of the known fall."""
    rng, rows = np.random.default_rng(seed), []
    for t in taken.to_dict("records"):
        a = cache[t["symbol"], t["side"]]
        day = t["time"].date()
        lo = hi = a["times"].get_loc(t["time"])
        while hi + 1 < len(a["day"]) and a["day"][hi + 1] == day:
            hi += 1
        ok = [k for k in range(lo, hi) if A.FIRST_ENTRY <= a["hhmm"][k] < A.LAST_ENTRY]
        if not ok:
            continue
        k = int(rng.choice(ok))
        entry = a["c"][k]
        scale = abs(entry) / abs(t["entry"])
        stop = entry - (t["entry"] - t["stop"]) * scale
        target = entry + (t["target"] - t["entry"]) * scale
        qty = size_of(entry, stop)
        if qty < 1:
            continue
        out = dict(t, qty=qty, entry=entry, stop=stop, target=target, time=a["times"][k])
        rows.append(follow(a, out, k, entry + abs(entry) * A.SLIPPAGE, start=k + 1))
    return pd.DataFrame(rows)


def report(name, t, cache):
    out = ["", A.summary(name, t)]
    if t.empty:
        return out
    wins, losses = t.net[t.net > 0].sum(), -t.net[t.net <= 0].sum()
    passed = len(t) >= 200 and (losses == 0 or wins / losses > 1.3)
    out.append(f"PASS MARK (200+ trades and PF above 1.3): {'PASSED' if passed else 'FAILED'}")
    out.append(f"Edge before charges: {B.edge(t)}")
    control = random_control(cache, t)
    if len(control):
        out.append(f"Random entry time:   {B.edge(control)}")
    out.append(f"Charges per trade: {(t.charges / t.risk_rs).mean():.2f}R")
    exits = t.reason.value_counts(normalize=True) * 100
    out.append("Exits: " + ", ".join(f"{k.lower()} {v:.0f}%" for k, v in exits.items()))
    out.append(A.summary("Buys", t[t.side > 0]))
    out.append(A.summary("Sells", t[t.side < 0]))
    for year, g in t.groupby([x.year for x in t.time]):
        out.append(f"{year}: {len(g)} tr, win {(g.net > 0).mean() * 100:.0f}%, Rs {g.net.sum():,.0f}")
    return out


def main():
    period = os.getenv("PERIOD") or "tune"
    if period not in ("tune", "final"):
        raise SystemExit("PERIOD must be tune or final")
    variants = VARIANTS if period == "tune" else [os.getenv("VARIANT") or "later-pdh"]
    if not set(variants) <= set(VARIANTS):
        raise SystemExit("VARIANT must be one of: " + ", ".join(VARIANTS))
    if os.getenv("TG_TOKEN") and os.getenv("TG_CHAT"):
        A.TG.update(token=os.environ["TG_TOKEN"], chat=os.environ["TG_CHAT"])

    data = B.load_kaggle(A.WATCHLIST)
    if period == "final":
        if not os.getenv("UPSTOX_TOKEN"):
            raise SystemExit("Set UPSTOX_TOKEN for the final period.")
        B.top_up(data)
        start = B.SPLIT - timedelta(days=60)        # warm-up for the older lines
        data = {s: df[df.index.date >= start] for s, df in data.items()}
    else:
        data = {s: df[df.index.date < B.SPLIT] for s, df in data.items()}
    data = {s: df for s, df in data.items() if len(df)}

    cache, orders = {}, []
    for symbol, df in data.items():
        for side, a in A.arrays_of(df).items():
            cache[symbol, side] = a
            found = find_orders(bars15(a), a, side, symbol)
            if period == "final":
                found = [x for x in found if x["time"].date() >= B.SPLIT]
            orders += found
    if not orders:
        raise SystemExit("No setups found. Check the data.")

    days = sorted({x["time"].date() for x in orders})
    out = [f"SNEAKY PIVOT, {period.upper()}: {days[0]:%b %Y} to {days[-1]:%b %Y}, {len(data)} stocks",
           f"After charges + slippage. Setups seen: {len(orders)}"]
    files = []
    for v in variants:
        rows = [resolve(cache[x["symbol"], x["side"]], x) for x in pick(orders, v)]
        t = A.portfolio(rows, "B")                  # "B" = no extra zone filter
        out += report(v, t, cache)
        if not t.empty:
            files.append(f"sneaky_{v}_{period}.csv")
            t.drop(columns=["at", "end"]).to_csv(files[-1], index=False)
    out += ["", "Note: the stock list is today's large companies, so results lean optimistic."]
    text = "\n".join(out)
    print(text)
    if A.TG:
        for i in range(0, len(text), 3900):
            A.send(text[i:i + 3900])
        for path in files:
            B.send_file(path)


if __name__ == "__main__":
    main()
