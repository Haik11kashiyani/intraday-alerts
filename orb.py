# Backtest of the 15-minute opening range breakout.
#   Range = high and low of the 09:15-09:30 candle.
#   close-*  a later 15m candle CLOSES outside the range, enter at the next candle's open
#   touch-*  enter the moment price crosses the range (followed on 5m candles)
#   *-2r     target = 2 x risk        *-day  no target, hold till the 15:05 candle
#   Stop = other side of the range. Buys and sells. One trade per stock per day.
#
#   PERIOD=tune   2015-2021, all 4 variants. Pick one.
#   PERIOD=final  2022 onwards, only VARIANT. Run it ONCE.
import os
from datetime import timedelta
import pandas as pd
import alerts as A
import backtest10 as B
import sneaky as S

VARIANTS = ["close-2r", "close-day", "touch-2r", "touch-day"]


def day_slices(a):
    start = 0
    for i in range(1, len(a["day"]) + 1):
        if i == len(a["day"]) or a["day"][i] != a["day"][start]:
            yield start, i
            start = i


def find_signals(arrays, volume, symbol=""):
    """First breakout of each day, for both entry styles. Only past candles are used."""
    up = arrays[1]
    o, h, l, c, hhmm = (up[k] for k in ("o", "h", "l", "c", "hhmm"))
    found, openings = {"close": [], "touch": []}, []
    for i0, i1 in day_slices(up):
        if i1 - i0 < 6 or hhmm[i0] != 915 or hhmm[i0 + 3] != 930:
            continue
        top, bottom = max(h[i0:i0 + 3]), min(l[i0:i0 + 3])
        # relative volume of the opening candle, used to choose between stocks
        vol = sum(volume[i0:i0 + 3])
        past = openings[-14:]
        rvol = vol / (sum(past) / len(past)) if len(past) >= 5 and sum(past) > 0 else 1.0
        openings.append(vol)

        def signal(kind, side, j, entry):
            a = arrays[side]
            stop = min(a["l"][i0:i0 + 3])           # other side of the range
            if entry > stop:
                found[kind].append(dict(symbol=symbol, side=side, time=a["times"][j], at=j,
                                        entry=entry, stop=stop, rvol=rvol))

        for j in range(i0 + 3, i1):                 # touch: first 5m candle outside
            if hhmm[j] >= A.LAST_ENTRY:
                break
            over, under = h[j] > top, l[j] < bottom
            if over or under:
                # if one candle crosses both, take the nearer side first (it gets stopped)
                side = 1 if over and (not under or top - o[j] <= o[j] - bottom) else -1
                signal("touch", side, j, top if side > 0 else -bottom)
                break

        for j in range(i0 + 3, i1 - 1):             # close: first 15m close outside
            last_of_15m = (hhmm[j] % 100) % 15 == 10
            if hhmm[j + 1] >= A.LAST_ENTRY:
                break
            if last_of_15m and (c[j] > top or c[j] < bottom):
                side = 1 if c[j] > top else -1
                signal("close", side, j + 1, arrays[side]["o"][j + 1])
                break
    return found


def run_trade(a, x, kind, goal):
    entry, stop, j = x["entry"], x["stop"], x["at"]
    out = dict(x, qty=S.size_of(entry, stop), state="CANCELLED", exit_time=x["time"],
               target=entry + (entry - stop) * (2 if goal == "2r" else 1000))
    if out["qty"] < 1:
        return out
    fill = max(a["o"][j], entry)
    fill += abs(fill) * A.SLIPPAGE          # breakout entries fill worse
    if kind == "touch":                     # filled inside candle j
        return S.follow(a, out, j, fill)
    return S.follow(a, out, j - 1, fill, start=j)       # filled at the open of candle j


def portfolio(rows):
    """Your limits: one position at a time, 2 a day. Same time: highest opening volume first."""
    kept, free_at, count = [], None, {}
    for t in sorted(rows, key=lambda t: (t["time"], -t["rvol"], t["symbol"])):
        day = t["time"].date()
        if t["state"] != "CLOSED" or count.get(day, 0) >= A.MAX_TRADES_PER_DAY:
            continue
        if free_at is not None and t["time"] <= free_at:
            continue
        kept.append(t)
        free_at, count[day] = t["exit_time"], count.get(day, 0) + 1
    return pd.DataFrame(kept)


def main():
    period = os.getenv("PERIOD") or "tune"
    if period not in ("tune", "final"):
        raise SystemExit("PERIOD must be tune or final")
    variants = VARIANTS if period == "tune" else [os.getenv("VARIANT") or "close-2r"]
    if not set(variants) <= set(VARIANTS):
        raise SystemExit("VARIANT must be one of: " + ", ".join(VARIANTS))
    if os.getenv("TG_TOKEN") and os.getenv("TG_CHAT"):
        A.TG.update(token=os.environ["TG_TOKEN"], chat=os.environ["TG_CHAT"])

    data = B.load_kaggle(A.WATCHLIST)
    if period == "final":
        if not os.getenv("UPSTOX_TOKEN"):
            raise SystemExit("Set UPSTOX_TOKEN for the final period.")
        B.top_up(data)
        start = B.SPLIT - timedelta(days=60)
        data = {s: df[df.index.date >= start] for s, df in data.items()}
    else:
        data = {s: df[df.index.date < B.SPLIT] for s, df in data.items()}

    cache, signals = {}, {"close": [], "touch": []}
    for symbol, df in data.items():
        if df.empty:
            continue
        arrays = A.arrays_of(df)
        cache[symbol, 1], cache[symbol, -1] = arrays[1], arrays[-1]
        volume = df.Volume.reindex(arrays[1]["times"]).fillna(0).tolist()
        for kind, found in find_signals(arrays, volume, symbol).items():
            if period == "final":
                found = [x for x in found if x["time"].date() >= B.SPLIT]
            signals[kind] += found
    if not signals["touch"]:
        raise SystemExit("No breakouts found. Check the data.")

    days = sorted({x["time"].date() for x in signals["touch"]})
    out = [f"OPENING BREAKOUT 15m, {period.upper()}: {days[0]:%b %Y} to {days[-1]:%b %Y}",
           "After charges + slippage."]
    files = []
    for v in variants:
        kind, goal = v.split("-")
        rows = [run_trade(cache[x["symbol"], x["side"]], x, kind, goal) for x in signals[kind]]
        t = portfolio(rows)
        out += S.report(v, t, cache)
        if not t.empty:
            files.append(f"orb_{v}_{period}.csv")
            t.drop(columns=["at"]).to_csv(files[-1], index=False)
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
