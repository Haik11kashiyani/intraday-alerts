# TELEGRAM alerts + LIVE paper-trading scanner (Upstox data). Places NO orders.
# Stock scanner + intraday BUY/SELL indicator (long only, 5-minute candles). For testing, not advice.
# SERVER version: secrets come from environment variables, no charts.
import numpy as np
import pandas as pd

# ---------------- SETTINGS ----------------
SYMBOL = "BLSE.NS"        # NSE symbol + .NS
USE_FILTERS = True        # False = only the 4 basic rules
RANGE_BARS = 12           # "sideways range" = previous 12 candles (1 hour)
SWING_BARS = 6            # stop-loss = lowest low of last 6 candles
RISK_RS = 500             # planned loss per trade, before charges
MAX_POSITION_RS = 60000   # includes leverage
REWARD_RISK = 1.5         # target = risk x this
ATR_MULT = 1.2            # stop is at least this many ATRs away
SLIPPAGE = 0.0005         # 0.05% worse price on each side
# Extra filters
VOL_MULT = 1.5            # volume must be 1.5x average
FIRST_ENTRY, LAST_ENTRY, SQUARE_OFF = "09:30", "14:30", "15:05"
MAX_TRADES_PER_DAY = 2


def add_indicators(df):
    df = df.copy()
    day = df.index.date
    typical = (df.High + df.Low + df.Close) / 3
    df["VWAP"] = (typical * df.Volume).groupby(day).cumsum() / df.Volume.groupby(day).cumsum()
    df["EMA9"] = df.Close.ewm(span=9, adjust=False).mean()
    df["EMA21"] = df.Close.ewm(span=21, adjust=False).mean()

    change = df.Close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss)

    prev = df.Close.shift(1)
    true_range = pd.concat([df.High - df.Low, (df.High - prev).abs(), (df.Low - prev).abs()], axis=1).max(axis=1)
    df["ATR"] = true_range.ewm(alpha=1 / 14, adjust=False).mean()

    # range and average volume use EARLIER candles of the SAME day only
    by_day = df.groupby(day)
    df["RangeHigh"] = by_day.High.transform(lambda s: s.shift(1).rolling(RANGE_BARS).max())
    df["AvgVol"] = by_day.Volume.transform(lambda s: s.shift(1).rolling(RANGE_BARS).mean())
    df["SwingLow"] = by_day.Low.transform(lambda s: s.rolling(SWING_BARS, min_periods=1).min())

    # 15-minute trend: only use 15m candles that have already closed
    c15 = df.Close.resample("15min").last().dropna()
    up15 = (c15 > c15.ewm(span=21, adjust=False).mean()).astype(int)
    up15.index = up15.index + pd.Timedelta("15min")
    pos = up15.index.searchsorted(df.index + pd.Timedelta("5min"), side="right") - 1
    df["Up15"] = np.where(pos >= 0, up15.to_numpy()[np.maximum(pos, 0)], 0).astype(bool)
    return df


def find_signals(df, use_filters):
    vol_needed = df.AvgVol * (VOL_MULT if use_filters else 1.0)
    buy = ((df.Close > df.VWAP)
           & (df.EMA9 > df.EMA21)
           & df.RSI.between(50, 70)
           & (df.Close > df.RangeHigh)
           & (df.Volume > vol_needed))
    if use_filters:
        t = df.index.strftime("%H:%M")
        buy &= df.Up15 & (t >= FIRST_ENTRY) & (t <= LAST_ENTRY)
    return buy


def charges(buy_value, sell_value):
    """Approximate Groww intraday NSE charges. Verify with your contract note."""
    brokerage = sum(min(20, max(5, 0.001 * v)) for v in (buy_value, sell_value))
    turnover = buy_value + sell_value
    exchange = 0.0000297 * turnover
    sebi_ipft = 0.000002 * turnover
    gst = 0.18 * (brokerage + exchange + sebi_ipft)
    return brokerage + exchange + sebi_ipft + gst + 0.00025 * sell_value + 0.00003 * buy_value


def backtest(df, use_filters):
    signal = find_signals(df, use_filters).to_numpy()
    times = df.index.strftime("%H:%M")
    dates = df.index.date
    trades, pos, count = [], None, {}

    for i in range(1, len(df)):
        row, d = df.iloc[i], dates[i]

        # enter at the NEXT candle's open after a signal
        if (pos is None and signal[i - 1] and dates[i - 1] == d and times[i] < SQUARE_OFF
                and (not use_filters or count.get(d, 0) < MAX_TRADES_PER_DAY)):
            entry = row.Open * (1 + SLIPPAGE)
            stop = min(df.SwingLow.iloc[i - 1], entry - ATR_MULT * df.ATR.iloc[i - 1])
            risk = entry - stop
            if risk > 0:
                qty = int(min(RISK_RS / risk, MAX_POSITION_RS / entry))
                if qty > 0:
                    pos = dict(time=df.index[i], entry=entry, stop=stop,
                               target=entry + REWARD_RISK * risk, qty=qty)
                    count[d] = count.get(d, 0) + 1

        if pos is None:
            continue

        price = reason = None
        last_bar_of_day = i + 1 < len(df) and dates[i + 1] != d
        if row.Low <= pos["stop"]:          # if stop and target both hit, assume stop
            price, reason = min(row.Open, pos["stop"]), "STOP"
        elif row.High >= pos["target"]:
            price, reason = pos["target"], "TARGET"
        elif times[i] >= SQUARE_OFF or last_bar_of_day:
            price, reason = row.Close, "TIME"

        if price is not None:
            exit_price = price * (1 - SLIPPAGE)
            q = pos["qty"]
            net = (exit_price - pos["entry"]) * q - charges(pos["entry"] * q, exit_price * q)
            trades.append({**pos, "exit_time": df.index[i], "exit": exit_price,
                           "reason": reason, "net": net})
            pos = None

    return pd.DataFrame(trades), pos


def report(name, trades):
    if trades.empty:
        print(f"{name}: no trades")
        return
    wins = (trades.net > 0).mean() * 100
    equity = trades.net.cumsum()
    worst = (equity - equity.cummax().clip(lower=0)).min()
    print(f"{name}: {len(trades)} trades | win rate {wins:.0f}% | "
          f"net Rs {trades.net.sum():,.0f} | avg Rs {trades.net.mean():,.0f} | "
          f"worst drawdown Rs {worst:,.0f}")


def status(df, open_pos):
    r = df.iloc[-1]
    print(f"\nLast closed candle: {df.index[-1]:%d %b %H:%M}  close Rs {r.Close:.2f}")
    for label, ok in [("Above VWAP", r.Close > r.VWAP),
                      ("EMA9 > EMA21", r.EMA9 > r.EMA21),
                      ("RSI 50-70", 50 <= r.RSI <= 70),
                      ("Volume breakout", r.Close > r.RangeHigh and
                       r.Volume > r.AvgVol * (VOL_MULT if USE_FILTERS else 1))]:
        print(f"  {'YES' if ok else 'no '}  {label}")
    if open_pos:
        print(f"Test position open: stop {open_pos['stop']:.2f}, target {open_pos['target']:.2f}")


# ---------------- STOCK SCANNER ----------------
# Edit this list freely. Symbols that fail to download are skipped.
WATCHLIST = """RELIANCE HDFCBANK ICICIBANK SBIN AXISBANK KOTAKBANK INFY TCS HCLTECH WIPRO
ITC LT BHARTIARTL MARUTI M&M SUNPHARMA CIPLA DRREDDY TATASTEEL JSWSTEEL HINDALCO VEDL
NTPC POWERGRID ONGC COALINDIA BPCL IOC ADANIENT ADANIPORTS BAJFINANCE TITAN ASIANPAINT
HINDUNILVR BEL HAL PNB BANKBARODA CANBK TATAPOWER DLF IRCTC RECLTD PFC SAIL BHEL
INDIGO TRENT BLSE""".split()

PICK_TIME = "10:00"     # stocks are chosen using data up to this time only
TOP_N = 3
LOOKBACK = 10           # days used for averages
MIN_VALUE_CR = 100      # average daily traded value, Rs crore (liquidity)
PRICE_RANGE = (100, 5000)
RANGE_PCT = (1.5, 6.0)  # average daily high-low range, %
MIN_RVOL = 1.3          # today's volume vs usual volume by PICK_TIME
MAX_MOVE = 4.0          # skip stocks already up more than this %


def morning_stats(df):
    """One row per day. Averages use PREVIOUS days only."""
    day = df.index.date
    early = df[df.index.strftime("%H:%M") < PICK_TIME]
    g, e = df.groupby(day), early.groupby(early.index.date)
    daily = pd.DataFrame({"close": g.Close.last(),
                          "range": (g.High.max() - g.Low.min()) / g.Close.last() * 100,
                          "value": (df.Close * df.Volume).groupby(day).sum() / 1e7})
    s = pd.DataFrame(index=daily.index)
    s["price"] = e.Close.last()
    s["move"] = (s.price / daily.close.shift(1) - 1) * 100
    early_vol = e.Volume.sum().reindex(daily.index)
    s["rvol"] = early_vol / early_vol.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK).mean()
    s["range"] = daily["range"].shift(1).rolling(LOOKBACK).mean()
    s["value"] = daily.value.shift(1).rolling(LOOKBACK).mean()
    typical = (early.High + early.Low + early.Close) / 3
    vwap = (typical * early.Volume).groupby(early.index.date).sum() / e.Volume.sum()
    s["above_vwap"] = s.price > vwap.reindex(s.index)
    return s


def pick(stats, nifty_move, day):
    rows = []
    for symbol, table in stats.items():
        if day not in table.index:
            continue
        r = table.loc[day]
        strength = r.move - nifty_move.get(day, np.nan)
        if (r.value >= MIN_VALUE_CR and PRICE_RANGE[0] <= r.price <= PRICE_RANGE[1]
                and RANGE_PCT[0] <= r["range"] <= RANGE_PCT[1] and r.rvol >= MIN_RVOL
                and 0 < r.move <= MAX_MOVE and strength > 0 and r.above_vwap):
            # score: unusual volume + beating the Nifty
            score = min(r.rvol, 5) + strength
            rows.append((score, symbol, round(r.rvol, 1), round(r.move, 2), round(strength, 2)))
    return sorted(rows, reverse=True)[:TOP_N]


def one_at_a_time(trades):
    """Your money can only be in one trade at once; max trades apply per day."""
    kept, free_at, count = [], None, {}
    for t in sorted(trades, key=lambda t: t["time"]):
        d = t["time"].date()
        if (free_at is None or t["time"] > free_at) and count.get(d, 0) < MAX_TRADES_PER_DAY:
            kept.append(t)
            free_at, count[d] = t["exit_time"], count.get(d, 0) + 1
    return pd.DataFrame(kept)


import contextlib, csv, gzip, io, json, os, time
from datetime import timedelta
from urllib.parse import quote
import requests

API = "https://api.upstox.com/v3/historical-candle"
NIFTY_KEY = "NSE_INDEX|Nifty 50"
HEADERS = {"Accept": "application/json"}


TG = {}
EARLY_GAP = 0.003        # heads-up when price is within 0.3% of the breakout level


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


def early_alert(data, symbols, sent):
    """GET READY message: everything is in place except the breakout itself."""
    for s in symbols:
        df = add_indicators(data[s])
        r, last = df.iloc[-1], df.index[-1]
        today = df[df.index.date == last.date()].tail(RANGE_BARS)
        end = last + pd.Timedelta("5min")
        if len(today) < RANGE_BARS or now_ist() - end >= pd.Timedelta("3min"):
            continue
        trigger = today.High.max()
        ready = (r.Close > r.VWAP and r.EMA9 > r.EMA21 and 50 <= r.RSI <= 70
                 and trigger * (1 - EARLY_GAP) <= r.Close <= trigger)
        if USE_FILTERS:
            ready = ready and r.Up15 and FIRST_ENTRY <= end.strftime("%H:%M") <= LAST_ENTRY
        key = (s, last.hour)          # at most one heads-up per stock per hour
        if ready and key not in sent:
            sent.add(key)
            volume = today.Volume.mean() * (VOL_MULT if USE_FILTERS else 1)
            send(f"GET READY: {s} (do NOT buy yet)\n"
                 f"Now Rs {r.Close:.2f}\n"
                 f"Buy signal only if a 5-min candle CLOSES above Rs {trigger:.2f}\n"
                 f"with volume above {volume:,.0f}\n"
                 f"Wait for the BUY message.")


def instrument_keys():
    url = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    rows = json.loads(gzip.decompress(requests.get(url, timeout=60).content))
    keys = {r["trading_symbol"]: r["instrument_key"] for r in rows
            if r.get("segment") == "NSE_EQ" and r.get("instrument_type") == "EQ"}
    out = {s: keys[s] for s in WATCHLIST if s in keys}
    out["^NSEI"] = NIFTY_KEY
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


def prepare(data):
    nifty = data["^NSEI"]
    n_close = nifty.Close.groupby(nifty.index.date).last()
    n_early = nifty[nifty.index.strftime("%H:%M") < PICK_TIME].Close
    move = (n_early.groupby(n_early.index.date).last() / n_close.shift(1) - 1) * 100
    stats = {s: morning_stats(df) for s, df in data.items() if s != "^NSEI" and len(df)}
    return stats, move, sorted(set(nifty.index.date))


def compare_ratios(data):
    """Same past picks, different reward:risk. Includes charges and slippage."""
    global REWARD_RISK
    stats, move, days = prepare(data)
    picks = {d: [p[1] for p in pick(stats, move, d)] for d in days}
    ind = {s: add_indicators(data[s]) for s in {s for p in picks.values() for s in p}}
    chosen_ratio = REWARD_RISK
    print("\nPast results by reward:risk")
    for ratio in (1.0, 1.5, 2.0, 2.5):
        REWARD_RISK = ratio
        rows = []
        for s, df in ind.items():
            trades, _ = backtest(df, USE_FILTERS)
            rows += [{**t, "symbol": s} for t in trades.to_dict("records")
                     if s in picks[t["time"].date()]]
        report(f"  1:{ratio}", one_at_a_time(rows))
    REWARD_RISK = chosen_ratio


def log(*row):
    new = not os.path.exists("paper_trades.csv")
    with open("paper_trades.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "stock", "action", "price", "qty", "stop", "target", "net"])
        w.writerow(row)


def check_exit(pos, df):
    """Walk through candles that closed after the last check."""
    for t, row in df[df.index > pos["last"]].iterrows():
        pos["last"] = t
        price = None
        if row.Low <= pos["stop"]:
            price, why = min(row.Open, pos["stop"]), "STOP"
        elif row.High >= pos["target"]:
            price, why = pos["target"], "TARGET"
        elif t.strftime("%H:%M") >= SQUARE_OFF:
            price, why = row.Close, "TIME"
        if price is not None:
            exit_price, q = price * (1 - SLIPPAGE), pos["qty"]
            net = (exit_price - pos["entry"]) * q - charges(pos["entry"] * q, exit_price * q)
            send(f"SELL / EXIT: {pos['symbol']} ({why})\n"
                 f"Time {now_ist():%H:%M} | price near Rs {exit_price:.2f} | qty {q}\n"
                 f"Result about Rs {net:,.0f} after charges\n"
                 f"If your Groww stop-loss or target already filled, do nothing. "
                 f"Otherwise exit and cancel the other order.")
            log(now_ist(), pos["symbol"], f"SELL {why}", round(exit_price, 2), q, "", "", round(net))
            return True
    return False


def look_for_buy(data, symbols):
    for s in symbols:
        df = add_indicators(data[s])
        last = df.index[-1]
        fresh = now_ist() - (last + pd.Timedelta("5min")) < pd.Timedelta("3min")
        if not (fresh and last.strftime("%H:%M") < SQUARE_OFF and find_signals(df, USE_FILTERS).iloc[-1]):
            continue
        entry = df.Close.iloc[-1] * (1 + SLIPPAGE)
        stop = min(df.SwingLow.iloc[-1], entry - ATR_MULT * df.ATR.iloc[-1])
        risk = entry - stop
        qty = int(min(RISK_RS / risk, MAX_POSITION_RS / entry))
        if qty < 1:
            continue
        target = entry + REWARD_RISK * risk
        r = df.iloc[-1]
        loss = risk * qty + charges(entry * qty, stop * qty)
        gain = (target - entry) * qty - charges(entry * qty, target * qty)
        send(f"BUY: {s} (NSE, Intraday)\n"
             f"Time {now_ist():%H:%M}\n"
             f"Buy near Rs {entry:.2f} (SKIP if above Rs {entry + 0.25 * risk:.2f})\n"
             f"Qty {qty} (value about Rs {entry * qty:,.0f})\n"
             f"Stop-loss Rs {stop:.2f} -> lose about Rs {loss:,.0f}\n"
             f"Target Rs {target:.2f} -> make about Rs {gain:,.0f}\n"
             f"Why: above VWAP, EMA9 > EMA21, RSI {r.RSI:.0f}, breakout above "
             f"Rs {r.RangeHigh:.2f} on {r.Volume / r.AvgVol:.1f}x volume\n"
             f"Exit by {SQUARE_OFF}. Set SL and target in Groww immediately.")
        log(now_ist(), s, "BUY", round(entry, 2), qty, round(stop, 2), round(target, 2), "")
        return dict(symbol=s, entry=entry, stop=stop, target=target, qty=qty, last=last)
    return None


def main():
    global FIRST_ENTRY
    FIRST_ENTRY = PICK_TIME
    token = os.getenv("UPSTOX_TOKEN", "").strip()
    HEADERS["Authorization"] = f"Bearer {token}"
    setup_telegram()
    keys = instrument_keys()
    print(f"Loading history for {len(keys) - 1} stocks (about a minute)...")
    data = {s: history(k) for s, k in keys.items()}
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        compare_ratios(data)
    print(buffer.getvalue())
    if os.getenv("BACKTEST_ONLY") == "1":
        send(buffer.getvalue().strip())
        return

    today = now_ist().date()
    if now_ist().weekday() >= 5:
        print("Weekend: market closed.")
        return
    while now_ist().strftime("%H:%M") < PICK_TIME:
        print(f"Waiting for {PICK_TIME}... {now_ist():%H:%M}")
        time.sleep(60)
    if now_ist().strftime("%H:%M") >= "15:30":
        print("Market is closed for today.")
        return

    refresh(data, keys, list(keys))
    if data["^NSEI"].index[-1].date() != today:
        print("No candles today. Market holiday?")
        return
    stats, move, _ = prepare(data)
    top = [p[1] for p in pick(stats, move, today)]
    if not top:
        send("No stock passes today. No trade is also a decision.")
        return
    send(f"Today's watch: {', '.join(top)} | reward:risk 1:{REWARD_RISK}")
    pos, taken, warned = None, 0, set()
    while True:
        if pos and check_exit(pos, data[pos["symbol"]]):
            pos = None
        elif pos is None and taken < MAX_TRADES_PER_DAY:
            pos = look_for_buy(data, top)
            taken += pos is not None
            if pos is None:
                early_alert(data, top, warned)
        now = now_ist()
        if now.strftime("%H:%M") >= "15:15" or (pos is None and taken >= MAX_TRADES_PER_DAY):
            break
        wait = 300 - (now.minute % 5 * 60 + now.second) + 15
        print(f"{now:%H:%M} watching" + (f" {pos['symbol']}" if pos else "") + "...")
        time.sleep(wait)
        refresh(data, keys, [pos["symbol"]] if pos else top)
    send("Done for today.")
    send_trade_file()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        send(f"Scanner stopped with an error: {type(e).__name__}. Check the Render logs.")
        raise
