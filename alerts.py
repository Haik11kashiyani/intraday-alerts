# TELEGRAM alerts + LIVE paper-trading scanner (Upstox data). Places NO orders.
# Strategy "Sweep -> Shift -> Gap" (5-minute candles, buy and sell). UNTESTED until backtest10.py
# says otherwise. For testing, not advice.
#   1) liquidity sweep: wick beyond a swing low / yesterday's low, close back inside
#   2) change of character (CHoCH): a candle CLOSES above the last lower high
#   3) confirmation: that move leaves a fair value gap (FVG)
#   4) entry: LIMIT order at the middle of the gap. Stop below the sweep low, target 2x risk
#   Setup A also needs the sweep inside a fresh demand zone. Setup B does not.
# Sells are the exact mirror image (the same code runs on upside-down prices).
import csv, gzip, json, os, time
from datetime import timedelta
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests

# ---------------- SETTINGS ----------------
SETUP = os.getenv("SETUP") or "A"   # "A" = demand/supply zone needed, "B" = no zone needed
SWING = 3                 # swing = highest/lowest of 3 candles on each side
CHOCH_BARS = 10           # CHoCH must come within 10 candles of the sweep
ENTRY_BARS = 10           # unfilled limit order is cancelled after 10 candles
STOP_BUFFER = 0.1         # stop this many ATRs beyond the sweep low
REWARD_RISK = 2.0
ZONE_IMPULSE = 2.0        # "strong rally" = at least 2 ATRs from the base
ZONE_BARS = 375           # zones expire after 5 trading days
ZONE_VISIT = 6            # sweep must come within 6 candles of the first retest
RISK_RS = 500             # planned loss per trade, before charges (0.5% of Rs 1 lakh)
MAX_POSITION_RS = 60000   # includes leverage
SLIPPAGE = 0.0005         # 0.05% worse price on every exit
FIRST_ENTRY, LAST_ENTRY, SQUARE_OFF = 925, 1430, 1505   # candle start times, HHMM
MAX_TRADES_PER_DAY = 2    # all stocks together; also 1 per stock per day

WATCHLIST = """RELIANCE HDFCBANK ICICIBANK SBIN AXISBANK KOTAKBANK INFY TCS HCLTECH WIPRO
ITC LT BHARTIARTL MARUTI M&M SUNPHARMA CIPLA DRREDDY TATASTEEL JSWSTEEL HINDALCO VEDL
NTPC POWERGRID ONGC COALINDIA BPCL IOC ADANIENT ADANIPORTS BAJFINANCE TITAN ASIANPAINT
HINDUNILVR BEL HAL PNB BANKBARODA CANBK TATAPOWER DLF IRCTC RECLTD PFC SAIL BHEL
INDIGO TRENT BLSE""".split()

def charges(buy_value, sell_value):
    """Approximate Groww intraday NSE charges. Verify with your contract note."""
    brokerage = sum(min(20, max(5, 0.001 * v)) for v in (buy_value, sell_value))
    turnover = buy_value + sell_value
    exchange = 0.0000297 * turnover
    sebi_ipft = 0.000002 * turnover
    gst = 0.18 * (brokerage + exchange + sebi_ipft)
    return brokerage + exchange + sebi_ipft + gst + 0.00025 * sell_value + 0.00003 * buy_value


def add_indicators(df):
    df = df.copy()
    prev = df.Close.shift(1)
    true_range = pd.concat([df.High - df.Low, (df.High - prev).abs(), (df.Low - prev).abs()], axis=1).max(axis=1)
    df["ATR"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()
    return df


def arrays_of(df):
    """Plain lists (fast). Key -1 is the same chart upside down, used for sells."""
    if "ATR" not in df:
        df = add_indicators(df)
    o, h, l, c = (df[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    common = dict(atr=df.ATR.tolist(), times=df.index,
                  hhmm=(df.index.hour * 100 + df.index.minute).tolist(),
                  day=np.array(df.index.date).tolist())
    return {1: dict(o=o.tolist(), h=h.tolist(), l=l.tolist(), c=c.tolist(), **common),
            -1: dict(o=(-o).tolist(), h=(-l).tolist(), l=(-h).tolist(), c=(-c).tolist(), **common)}


def find_orders(a, side, symbol=""):
    """Walk forward candle by candle. Candle i only ever sees candles up to i."""
    o, h, l, c, atr, day, hhmm = (a[k] for k in ("o", "h", "l", "c", "atr", "day", "hhmm"))
    orders, highs, levels, zones = [], [], [], []
    sweep, start = None, 0
    for i in range(len(c)):
        if i and day[i] != day[i - 1]:
            levels = [min(l[start:i])]              # yesterday's low
            start, sweep = i, None

        # zones: retire broken or old ones, mark the first retest
        zones = [z for z in zones if c[i] >= z["low"] and i - z["born"] <= ZONE_BARS]
        for z in zones:
            if z["touch"] is None and l[i] <= z["high"]:
                z["touch"] = i

        # break of structure by a strong rally creates a demand zone
        if highs and not highs[-1]["broken"] and c[i] > highs[-1]["price"]:
            highs[-1]["broken"] = True
            first = highs[-1]["at"]
            low_at = min(range(first, i + 1), key=l.__getitem__)
            if c[i] - l[low_at] >= ZONE_IMPULSE * atr[i]:
                for b in range(low_at, max(low_at - 6, -1), -1):
                    if c[b] < o[b]:                 # last down candle before the rally
                        zones.append(dict(low=min(l[b], l[low_at]), high=h[b], born=i, touch=None))
                        break

        # liquidity sweep
        taken = [x for x in levels if l[i] < x]
        levels = [x for x in levels if l[i] >= x]
        if (any(c[i] > x for x in taken) and len(highs) >= 2
                and highs[-1]["price"] < highs[-2]["price"]          # it is a LOWER high
                and highs[-1]["price"] > c[i] and i - highs[-1]["at"] <= 75):
            in_zone = any(z["born"] < i and z["touch"] is not None and i - z["touch"] <= ZONE_VISIT
                          and l[i] <= z["high"] and c[i] >= z["low"] for z in zones)
            sweep = dict(at=i, low=l[i], lh=highs[-1]["price"], choch=None,
                         zone=in_zone or bool(sweep and sweep["zone"]))
        elif sweep:
            if c[i] < sweep["low"]:
                sweep = None
            elif sweep["choch"] is None:
                if c[i] > sweep["lh"]:
                    sweep["choch"] = i
                elif i - sweep["at"] >= CHOCH_BARS:
                    sweep = None

        # confirmation: a fair value gap inside the up-move (may complete 1 candle after CHoCH)
        if sweep and sweep["choch"] is not None:
            gap = next((k for k in range(i, sweep["at"] + 1, -1) if l[k] > h[k - 2]), None)
            if gap is not None:
                entry = (h[gap - 2] + l[gap]) / 2
                stop = sweep["low"] - STOP_BUFFER * atr[i]
                if c[i] > entry > stop and FIRST_ENTRY <= hhmm[i] < LAST_ENTRY:
                    orders.append(dict(symbol=symbol, side=side, at=i, time=a["times"][i], entry=entry,
                                       stop=stop, target=entry + REWARD_RISK * (entry - stop),
                                       zone=sweep["zone"]))
                sweep = None
            elif i > sweep["choch"]:
                sweep = None

        # confirm swings only AFTER the candles on the right have closed
        p = i - SWING
        if p >= SWING:
            if h[p] > max(h[p - SWING:p]) and h[p] >= max(h[p + 1:i + 1]):
                highs.append(dict(price=h[p], at=p, broken=False))
                del highs[:-2]
            if p >= start and l[p] < min(l[p - SWING:p]) and l[p] <= min(l[p + 1:i + 1]):
                levels.append(l[p])
    return orders


def resolve(a, order, complete=True):
    """What happened to one order. complete=False while the day is still running."""
    at, entry = order["at"], order["entry"]
    o, h, l, c, hhmm, day = (a[k] for k in ("o", "h", "l", "c", "hhmm", "day"))
    qty = int(min(RISK_RS / (entry - order["stop"]), MAX_POSITION_RS / abs(entry)))
    out = dict(order, qty=qty, state="PENDING", fill_time=None, exit_time=None)
    if qty < 1:
        return dict(out, state="CANCELLED", exit_time=order["time"])
    fill, j = None, at + 1
    while j < len(c) and day[j] == day[at]:
        if fill is None:
            if j - at > ENTRY_BARS or hhmm[j] >= LAST_ENTRY:
                return dict(out, state="CANCELLED", exit_time=a["times"][j])
            if l[j] < entry:                # price must trade THROUGH the limit
                fill = min(o[j], entry)
                out.update(state="OPEN", fill_time=a["times"][j])
                filled_at = j
        if fill is not None:
            price = why = None
            if l[j] <= order["stop"]:       # stop and target in one candle: assume stop
                price, why = (min(o[j], order["stop"]) if j > filled_at else min(fill, order["stop"])), "STOP"
            elif j > filled_at and h[j] >= order["target"]:
                price, why = order["target"], "TARGET"
            elif hhmm[j] >= SQUARE_OFF:
                price, why = c[j], "TIME"
            if price is not None:
                return close(out, a, j, fill, price, why)
        j += 1
    if not complete:
        return out
    if fill is None:
        return dict(out, state="CANCELLED", exit_time=a["times"][j - 1])
    return close(out, a, j - 1, fill, c[j - 1], "TIME")


def close(out, a, j, fill, price, why):
    qty, side = out["qty"], out["side"]
    exit_price = price - abs(price) * SLIPPAGE
    buy, sell = (fill, exit_price) if side > 0 else (-exit_price, -fill)
    cost = charges(buy * qty, sell * qty)
    gross = (exit_price - fill) * qty
    out.update(state="CLOSED", exit_time=a["times"][j], reason=why, fill=side * fill,
               exit=side * exit_price, gross=gross, charges=cost, net=gross - cost,
               risk_rs=(out["entry"] - out["stop"]) * qty)
    return out


def all_trades(data, first_day=None):
    """Every order for every stock, resolved. No portfolio limit yet."""
    rows = []
    for symbol, df in data.items():
        both = arrays_of(df)
        for side, a in both.items():
            rows += [resolve(a, x) for x in find_orders(a, side, symbol)
                     if first_day is None or x["time"].date() >= first_day]
    return rows


def portfolio(rows, setup):
    """One order or position at a time, 2 filled trades a day, 1 per stock per day."""
    kept, free_at, count, traded = [], None, {}, set()
    for t in sorted(rows, key=lambda t: (t["time"], t["symbol"], t["side"])):
        d = t["time"].date()
        if ((setup == "A" and not t["zone"]) or (free_at is not None and t["time"] <= free_at)
                or count.get(d, 0) >= MAX_TRADES_PER_DAY or (d, t["symbol"]) in traded):
            continue
        free_at = t["exit_time"]
        if t["state"] == "CLOSED":
            kept.append(t)
            count[d] = count.get(d, 0) + 1
            traded.add((d, t["symbol"]))
    return pd.DataFrame(kept)


def summary(name, t):
    if t.empty:
        return f"{name}: no trades"
    wins, losses = t.net[t.net > 0].sum(), -t.net[t.net <= 0].sum()
    equity = t.net.cumsum()
    worst = (equity - equity.cummax().clip(lower=0)).min()
    pf = wins / losses if losses > 0 else float("inf")
    return (f"{name}: {len(t)} trades, win {(t.net > 0).mean() * 100:.0f}%, net Rs {t.net.sum():,.0f}, "
            f"PF {pf:.2f}, max DD Rs {worst:,.0f}")


API = "https://api.upstox.com/v3/historical-candle"
HEADERS = {"Accept": "application/json"}


TG = {}


def send(text):
    """Print the message and push it to your Telegram."""
    print("\a\n" + text)
    if not TG:
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{TG['token']}/sendMessage",
                          data={"chat_id": TG["chat"], "text": text}, timeout=20)
        if r.ok:
            return True
        print(f"  Telegram refused the message ({r.status_code})")
    except requests.RequestException:
        print("  Telegram not reachable")   # don't print the error: it contains the token
    return False


def setup_telegram():
    missing = [k for k in ("UPSTOX_TOKEN", "TG_TOKEN", "TG_CHAT") if not os.getenv(k)]
    if missing:
        raise SystemExit("Set these environment variables: " + ", ".join(missing))
    TG.update(token=os.environ["TG_TOKEN"], chat=os.environ["TG_CHAT"])
    if not send("Scanner connected. Alerts will come here."):
        raise SystemExit("Telegram test failed. Check TG_TOKEN and TG_CHAT.")


def send_trade_file():
    """The server's disk is wiped after each run, so send the record out."""
    if not os.path.exists("paper_trades.csv"):
        return
    try:
        with open("paper_trades.csv", "rb") as f:
            r = requests.post(f"https://api.telegram.org/bot{TG['token']}/sendDocument",
                              data={"chat_id": TG["chat"]},
                              files={"document": (f"trades_{now_ist():%Y-%m-%d}.csv", f)}, timeout=30)
        if not r.ok:
            print("Could not send the trade file")
    except requests.RequestException:
        print("Could not send the trade file")


def instrument_keys():
    url = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    rows = json.loads(gzip.decompress(requests.get(url, timeout=60).content))
    keys = {r["trading_symbol"]: r["instrument_key"] for r in rows
            if r.get("segment") == "NSE_EQ" and r.get("instrument_type") == "EQ"}
    out = {s: keys[s] for s in WATCHLIST if s in keys}
    return out


def candles(url):
    time.sleep(0.15)                       # stay inside the rate limit
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code == 401:
        raise SystemExit("Token rejected. Generate a new Analytics Token.")
    r.raise_for_status()
    rows = [c[:6] for c in r.json()["data"]["candles"]]
    df = pd.DataFrame(rows, columns=["Time", "Open", "High", "Low", "Close", "Volume"])
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("Time"), utc=True)).tz_convert("Asia/Kolkata")
    return df.astype(float).sort_index()


def now_ist():
    return pd.Timestamp.now(tz="Asia/Kolkata")


def history(key):
    """Two 28-day blocks of past 5-minute candles."""
    today = now_ist().date()
    parts = []
    for back in (1, 29):
        to = today - timedelta(days=back)
        parts.append(candles(f"{API}/{quote(key)}/minutes/5/{to}/{to - timedelta(days=27)}"))
    return pd.concat(parts).sort_index()


def refresh(data, keys, symbols):
    """Add today's finished candles."""
    for s in symbols:
        try:
            today = candles(f"{API}/intraday/{quote(keys[s])}/minutes/5")
        except requests.RequestException as e:
            print(f"  {s}: {e}")
            continue
        today = today[today.index + pd.Timedelta("5min") <= now_ist()]
        df = pd.concat([data[s], today]).sort_index()
        data[s] = df[~df.index.duplicated(keep="last")]


def log(*row):
    new = not os.path.exists("paper_trades.csv")
    with open("paper_trades.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "stock", "action", "price", "qty", "stop", "target", "net"])
        w.writerow(row)


def message(t, event):
    s, buy = t["symbol"], t["side"] > 0
    entry, stop, target = (abs(t[k]) for k in ("entry", "stop", "target"))
    if event == "NEW":
        until = t["time"] + pd.Timedelta(minutes=5 * (ENTRY_BARS + 1))
        until = min(until, t["time"].replace(hour=LAST_ENTRY // 100, minute=LAST_ENTRY % 100))
        risk = abs(entry - stop) * t["qty"]
        return (f"{'BUY' if buy else 'SELL (short)'} LIMIT order: {s} (NSE, Intraday), setup {SETUP}\n"
                f"Limit Rs {entry:.2f}, qty {t['qty']}\n"
                f"Stop-loss Rs {stop:.2f} (risk about Rs {risk:,.0f} + charges)\n"
                f"Target Rs {target:.2f}\n"
                f"Cancel if not filled by {until:%H:%M}. Exit by 15:10.\n"
                f"Why: liquidity sweep, CHoCH, FVG{', zone' if t['zone'] else ''}")
    if event == "OPEN":
        return f"FILLED: {s} at about Rs {entry:.2f}. Set stop Rs {stop:.2f} and target Rs {target:.2f} now."
    if event == "CANCELLED":
        return f"CANCEL the {s} limit order: it did not fill in time."
    return (f"EXIT: {s} ({t['reason']}) near Rs {abs(t['exit']):.2f}, about Rs {t['net']:,.0f} after charges.\n"
            f"If Groww already filled your stop or target, do nothing. Otherwise exit now and cancel "
            f"the other order.")


def step(data, book, now):
    """One 5-minute check. book keeps today's alerted orders."""
    last_start = now.floor("5min") - pd.Timedelta("5min")
    day_over = last_start.hour * 100 + last_start.minute >= SQUARE_OFF
    cache = {}

    def arrays(s):
        if s not in cache:
            cache[s] = arrays_of(data[s])
        return cache[s]

    def update(item):
        a = arrays(item["symbol"])[item["side"]]
        i = a["times"].get_loc(item["time"])
        t = resolve(a, dict(item["order"], at=i), complete=day_over)
        if t["state"] != item["state"]:
            if t["fill_time"] is not None and item["state"] == "PENDING":
                send(message(t, "OPEN"))
                log(now, t["symbol"], "FILLED", round(abs(t["entry"]), 2), t["qty"],
                    round(abs(t["stop"]), 2), round(abs(t["target"]), 2), "")
            if t["state"] == "CANCELLED":
                send(message(t, "CANCELLED"))
            if t["state"] == "CLOSED":
                send(message(t, "CLOSED"))
                log(now, t["symbol"], "EXIT " + t["reason"], round(abs(t["exit"]), 2), t["qty"],
                    "", "", round(t["net"]))
            item["state"] = t["state"]

    for item in book:
        if item["state"] in ("PENDING", "OPEN"):
            update(item)
    busy = any(x["state"] in ("PENDING", "OPEN") for x in book)
    filled = sum(x["state"] == "CLOSED" for x in book)
    if busy or filled >= MAX_TRADES_PER_DAY:
        return
    done = {x["symbol"] for x in book if x["state"] == "CLOSED"}
    for s in sorted(data):
        if s in done or data[s].index[-1] != last_start:
            continue
        for side, a in arrays(s).items():
            for x in find_orders(a, side, s):
                if x["time"] != last_start or (SETUP == "A" and not x["zone"]):
                    continue
                t = resolve(a, x, complete=False)
                if t["state"] == "PENDING":
                    send(message(t, "NEW"))
                    book.append(dict(symbol=s, side=side, time=x["time"], order=x, state="PENDING"))
                    return


def recent_results(data):
    out = ["Recent history (about 2 months, too short to judge anything)", "After charges + slippage"]
    rows = all_trades(data)
    out += [summary(f"Setup {s}", portfolio(rows, s)) for s in ("A", "B")]
    return "\n".join(out)


def main():
    HEADERS["Authorization"] = f"Bearer {os.getenv('UPSTOX_TOKEN', '').strip()}"
    setup_telegram()
    keys = instrument_keys()
    print(f"Loading history for {len(keys)} stocks (about a minute)...")
    data = {s: history(k) for s, k in keys.items()}
    if os.getenv("BACKTEST_ONLY") == "1":
        text = recent_results(data)
        print(text)
        send(text)
        return

    today = now_ist().date()
    if now_ist().weekday() >= 5:
        print("Weekend: market closed.")
        return
    if now_ist().strftime("%H:%M") >= "15:30":
        print("Market is closed for today.")
        return
    while now_ist().strftime("%H:%M") < "09:30":
        time.sleep(30)
    refresh(data, keys, list(keys))
    if not any(df.index[-1].date() == today for df in data.values()):
        print("No candles today. Market holiday?")
        return
    send(f"Scanning {len(keys)} stocks, setup {SETUP}, reward:risk 1:{REWARD_RISK:g}")
    book = []
    while True:
        step(data, book, now_ist())
        now = now_ist()
        filled = sum(x["state"] == "CLOSED" for x in book)
        if now.strftime("%H:%M") >= "15:15" or filled >= MAX_TRADES_PER_DAY:
            break
        wait = 300 - (now.minute % 5 * 60 + now.second) + 10
        print(f"{now:%H:%M} watching...")
        time.sleep(wait)
        refresh(data, keys, list(keys))
    send("Done for today.")
    send_trade_file()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        send(f"Scanner stopped with an error: {type(e).__name__}. Check the run logs.")
        raise
