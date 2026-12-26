# Long backtest on REAL data, same rules as alerts.py.
# 2015 onwards: public Kaggle dataset (unofficial). Later dates: your Upstox API.
import glob, os, time
from datetime import timedelta
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests
import alerts as A

DATASET = "debashis74017/stock-market-data-nifty-100-stocks-5-min-data"
COLS = ["Open", "High", "Low", "Close", "Volume"]


def load_kaggle(symbols):
    folder = os.getenv("DATA_DIR")
    if not folder:
        import kagglehub                      # public dataset, no key needed
        folder = kagglehub.dataset_download(DATASET)
    files = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
    by_name = {os.path.basename(f)[:-4].split("_")[0].strip().upper(): f for f in files}
    wanted = {s: s for s in symbols}
    wanted["^NSEI"] = "NIFTY 50"
    out = {}
    for key, name in wanted.items():
        if name not in by_name:
            continue
        df = pd.read_csv(by_name[name], usecols=lambda c: c.strip().lower() in
                         ("date", "datetime", "timestamp", "open", "high", "low", "close", "volume"))
        df.columns = [c.strip().lower() for c in df.columns]
        stamp = next(c for c in ("date", "datetime", "timestamp") if c in df.columns)
        idx = pd.DatetimeIndex(pd.to_datetime(df.pop(stamp)))
        df.index = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
        df = df.rename(columns=str.title)
        if "Volume" not in df:
            df["Volume"] = 0.0
        df = df[COLS].astype(float).dropna().sort_index().between_time("09:15", "15:25")
        out[key] = df[~df.index.duplicated()]
    if "^NSEI" not in out or len(out) < 10:
        raise SystemExit(f"Could not match the files. Found: {sorted(by_name)[:120]}")
    return out


def fetch(url):
    """Upstox request that waits out the rate limit."""
    for _ in range(40):
        time.sleep(0.8)
        try:
            return A.candles(url)
        except requests.HTTPError as e:
            if e.response.status_code != 429:
                raise
            time.sleep(60)
    raise SystemExit("Upstox rate limit did not clear.")


def top_up(data):
    """Add real candles from where the dataset ends (not before 2022) to yesterday."""
    token = os.getenv("UPSTOX_TOKEN", "").strip()
    A.HEADERS["Authorization"] = f"Bearer {token}"
    keys = A.instrument_keys()
    yesterday = A.now_ist().date() - timedelta(days=1)
    for s, key in keys.items():
        if s not in data:
            continue
        start = max(data[s].index[-1].date() + timedelta(days=1), pd.Timestamp("2022-01-01").date())
        parts, to = [data[s]], yesterday
        try:
            while to >= start:
                first = max(start, to - timedelta(days=27))
                new = fetch(f"{A.API}/{quote(key)}/minutes/5/{to}/{first}")
                if len(new):
                    parts.append(new)
                to = first - timedelta(days=1)
        except requests.HTTPError as e:
            print(f"{s}: Upstox error {e.response.status_code}, using dataset only")
            continue
        df = pd.concat(parts).sort_index()
        data[s] = df[~df.index.duplicated()]
        print(f"{s}: {data[s].index[0]:%Y-%m} to {data[s].index[-1]:%Y-%m}")


def day_arrays(df, signal):
    """Split one stock's indicator table into per-day arrays (fast)."""
    cols = [df[c].to_numpy() for c in ("Open", "High", "Low", "Close", "SwingLow", "ATR")]
    hhmm = (df.index.hour * 100 + df.index.minute).to_numpy()
    dates = np.array(df.index.date)
    edges = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(df)]
    return {dates[a]: (df.index[a:b], hhmm[a:b], signal[a:b], *[c[a:b] for c in cols])
            for a, b in zip(edges[:-1], edges[1:])}


def day_trades(arrays, symbol, ratio):
    """Same entry and exit logic as alerts.backtest, for one stock on one day."""
    times, hhmm, signal, o, h, l, c, swing, atr = arrays
    square_off = int(A.SQUARE_OFF.replace(":", ""))
    trades, pos, best = [], None, 0.0
    for i in range(1, len(o)):
        if pos is None and signal[i - 1] and hhmm[i] < square_off and len(trades) < A.MAX_TRADES_PER_DAY:
            entry = o[i] * (1 + A.SLIPPAGE)
            stop = min(swing[i - 1], entry - A.ATR_MULT * atr[i - 1])
            risk = entry - stop
            if risk > 0:
                qty = int(min(A.RISK_RS / risk, A.MAX_POSITION_RS / entry))
                if qty > 0:
                    pos = (i, entry, stop, entry + ratio * risk, qty)
                    best = entry
        if pos is None:
            continue
        start, entry, stop, target, qty = pos
        price = reason = None
        if l[i] <= stop:
            price, reason = min(o[i], stop), "STOP"
        elif h[i] >= target:
            price, reason = target, "TARGET"
        elif hhmm[i] >= square_off or i == len(o) - 1:
            price, reason = c[i], "TIME"
        if reason != "STOP":
            best = max(best, h[i])
        if price is not None:
            exit_price = price * (1 - A.SLIPPAGE)
            cost = A.charges(entry * qty, exit_price * qty)
            trades.append(dict(symbol=symbol, time=times[start], entry=entry, stop=stop,
                               target=target, qty=qty, exit_time=times[i], exit=exit_price,
                               reason=reason, charges=cost,
                               net=(exit_price - entry) * qty - cost,
                               gross=(price - o[start]) * qty,
                               slip=(entry - o[start] + price - exit_price) * qty,
                               risk_rs=(entry - stop) * qty,
                               mfe_r=(best - entry) / (entry - stop)))
            pos = None
    return trades


def line(name, t):
    if t.empty:
        return f"{name}: no trades"
    equity = t.net.cumsum()
    worst = (equity - equity.cummax().clip(lower=0)).min()
    return (f"{name}: {len(t)} tr, win {(t.net > 0).mean() * 100:.0f}%, "
            f"net Rs {t.net.sum():,.0f}, max DD Rs {worst:,.0f}")


def send_file(path):
    try:
        with open(path, "rb") as f:
            r = requests.post(f"https://api.telegram.org/bot{A.TG['token']}/sendDocument",
                              data={"chat_id": A.TG["chat"]}, files={"document": (path, f)}, timeout=120)
        print("File sent" if r.ok else "Could not send the file")
    except requests.RequestException:
        print("Could not send the file")


def run(data):
    A.FIRST_ENTRY = A.PICK_TIME
    stats, move, days = A.prepare(data)
    picks = {d: [p[1] for p in A.pick(stats, move, d)] for d in days}
    symbols = sorted(s for s in data if s != "^NSEI")
    results = {}
    arrays = {True: {}, False: {}}
    for s in symbols:
        ind = A.add_indicators(data[s])
        for filters in (True, False):
            arrays[filters][s] = day_arrays(ind, A.find_signals(ind, filters).to_numpy())

    for name, ratio, filters in [("1:1", 1.0, True), ("1:1.5", 1.5, True), ("1:2", 2.0, True),
                                 ("1:2.5", 2.5, True), ("4 rules only 1:1.5", 1.5, False)]:
        rows = []
        for d, chosen in picks.items():
            for s in chosen:
                if d in arrays[filters][s]:
                    rows += day_trades(arrays[filters][s][d], s, ratio)
        results[name] = A.one_at_a_time(rows)
    return days, results, picks, arrays[True]


def collect(arrays, choose, ratio=1.5, signal_of=None):
    """All trades (no money limit) for chosen stock-days, for fair comparison."""
    rows = []
    for d, stocks in choose.items():
        for s in stocks:
            if d not in arrays[s]:
                continue
            day = arrays[s][d]
            if signal_of:
                day = day[:2] + (signal_of(day),) + day[3:]
            rows += day_trades(day, s, ratio)
    return pd.DataFrame(rows)


def edge(name, t):
    """Average result BEFORE slippage and charges, in units of risk (R)."""
    if t.empty:
        return f"{name}: no trades"
    r = t.gross / t.risk_rs
    return f"{name}: {r.mean():+.3f}R +/- {1.96 * r.std() / np.sqrt(len(r)):.3f} ({len(r)} tr)"


def diagnose(days, picks, arrays, taken):
    rng = np.random.default_rng(1)

    def random_time(day):
        hhmm = day[1]
        signal = np.zeros(len(hhmm), bool)
        ok = np.flatnonzero((hhmm >= 1000) & (hhmm <= 1430))
        if len(ok):
            signal[rng.choice(ok)] = True
        return signal

    random_stocks = {}
    for d, chosen in picks.items():
        pool = [s for s in arrays if d in arrays[s]]
        if chosen and pool:
            random_stocks[d] = list(rng.choice(pool, size=min(len(chosen), len(pool)), replace=False))

    mine = collect(arrays, picks)
    out = ["ROOT CAUSE CHECK (1:1.5)", ""]
    if taken.empty or mine.empty:
        return "\n".join(out + ["No trades to analyse."])
    n = len(taken)
    out += ["1) Where the money goes (per trade)",
            f"Price movement: Rs {taken.gross.sum() / n:+,.0f}",
            f"Slippage: Rs {-taken.slip.sum() / n:,.0f}",
            f"Charges: Rs {-taken.charges.sum() / n:,.0f}",
            f"Net: Rs {taken.net.sum() / n:+,.0f}",
            "", "2) Edge before costs",
            edge("My picks + my signal", mine),
            edge("My picks + RANDOM time", collect(arrays, picks, signal_of=random_time)),
            edge("RANDOM stocks + my signal", collect(arrays, random_stocks)),
            "", "3) How far trades went in profit"]
    out += [f"Reached +{x}R: {(taken.mfe_r >= x).mean() * 100:.0f}%" for x in (0.5, 1.0, 1.5)]
    exits = taken.reason.value_counts(normalize=True) * 100
    out += [f"Exits: target {exits.get('TARGET', 0):.0f}%, stop {exits.get('STOP', 0):.0f}%, "
            f"time {exits.get('TIME', 0):.0f}%", "", "4) By entry hour (before costs)"]
    for hour, g in mine.groupby([x.hour for x in mine.time]):
        out.append(edge(f"{hour}:00", g))
    return "\n".join(out)


def report(days, results):
    out = [f"REAL DATA BACKTEST {days[0]:%b %Y} to {days[-1]:%b %Y}", "After charges + slippage", ""]
    out += [line(n, t) for n, t in results.items()]
    t = results["1:1.5"]
    if not t.empty:
        wins, losses = t.net[t.net > 0], t.net[t.net <= 0]
        pf = wins.sum() / -losses.sum() if losses.sum() < 0 else float("inf")
        out += ["", f"1:1.5: profit factor {pf:.2f}, avg Rs {t.net.mean():,.0f} per trade, "
                    f"charges Rs {t.charges.sum():,.0f}", "", "Year by year (1:1.5)"]
        for year, g in t.groupby([x.year for x in t.time]):
            out.append(f"{year}: {len(g)} tr, win {(g.net > 0).mean() * 100:.0f}%, Rs {g.net.sum():,.0f}")
    out += ["", "Note: the stock list is today's large companies, so results lean optimistic."]
    return "\n".join(out)


def main():
    A.setup_telegram()
    data = load_kaggle(A.WATCHLIST)
    top_up(data)
    days, results, picks, arrays = run(data)
    text = report(days, results)
    print(text)
    A.send(text)
    diagnosis = diagnose(days, picks, arrays, results["1:1.5"])
    print(diagnosis)
    A.send(diagnosis)
    if not results["1:1.5"].empty:
        results["1:1.5"].to_csv("trades_10y.csv", index=False)
        send_file("trades_10y.csv")


if __name__ == "__main__":
    main()
