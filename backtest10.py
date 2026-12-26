# Long backtest of Sweep -> Shift -> Gap on REAL data, same code as alerts.py.
# 2015 onwards: public Kaggle dataset (unofficial). Later dates: your Upstox API.
#   PERIOD=tune   2015-2021, setups A and B side by side. Choose your settings here.
#   PERIOD=final  2022 onwards, only the setup in SETUP. Run it ONCE.
import glob, os, time
from datetime import date, timedelta
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests
import alerts as A

DATASET = "debashis74017/stock-market-data-nifty-100-stocks-5-min-data"
COLS = ["Open", "High", "Low", "Close", "Volume"]
PERIOD = os.getenv("PERIOD") or "tune"
SPLIT = date(2022, 1, 1)


def load_kaggle(symbols):
    folder = os.getenv("DATA_DIR")
    if not folder:
        import kagglehub                      # public dataset, no key needed
        folder = kagglehub.dataset_download(DATASET)
    files = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
    by_name = {os.path.basename(f)[:-4].split("_")[0].strip().upper(): f for f in files}
    wanted = {s: s for s in symbols}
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
    if len(out) < 10:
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


def send_file(path):
    try:
        with open(path, "rb") as f:
            r = requests.post(f"https://api.telegram.org/bot{A.TG['token']}/sendDocument",
                              data={"chat_id": A.TG["chat"]}, files={"document": (path, f)}, timeout=120)
        print("File sent" if r.ok else "Could not send the file")
    except requests.RequestException:
        print("Could not send the file")


def random_control(data, taken, seed=1):
    """Same stock, day, side, stop size and target, but a RANDOM entry time."""
    rng, rows, cache = np.random.default_rng(seed), [], {}
    for t in taken.to_dict("records"):
        s = t["symbol"]
        if s not in cache:
            cache[s] = A.arrays_of(data[s])
        a = cache[s][t["side"]]
        day = t["time"].date()
        i = a["times"].get_loc(t["time"])
        lo, hi = i, i
        while lo > 0 and a["day"][lo - 1] == day:
            lo -= 1
        while hi + 1 < len(a["day"]) and a["day"][hi + 1] == day:
            hi += 1
        ok = [k for k in range(lo, hi + 1) if A.FIRST_ENTRY <= a["hhmm"][k] < A.LAST_ENTRY]
        k = int(rng.choice(ok))
        entry = a["c"][k]
        risk = (t["entry"] - t["stop"]) / abs(t["entry"]) * abs(entry)
        order = dict(t, at=k, time=a["times"][k], entry=entry, stop=entry - risk,
                     target=entry + A.REWARD_RISK * risk)
        r = A.resolve(a, order)
        if r["state"] == "CLOSED":
            rows.append(r)
    return pd.DataFrame(rows)


def edge(t):
    r = t.gross / t.risk_rs
    return f"{r.mean():+.3f}R +/- {1.96 * r.std() / np.sqrt(len(r)):.3f}"


def report(name, data, t):
    out = ["", A.summary(name, t)]
    if t.empty:
        return out
    wins, losses = t.net[t.net > 0].sum(), -t.net[t.net <= 0].sum()
    passed = len(t) >= 200 and (losses == 0 or wins / losses > 1.3)
    out.append(f"PASS MARK (200+ trades and PF above 1.3): {'PASSED' if passed else 'FAILED'}")
    control = random_control(data, t)
    out.append(f"Edge before charges: {edge(t)}")
    if len(control):
        out.append(f"Random entry time:   {edge(control)}")
    out.append(f"Charges per trade: {(t.charges / t.risk_rs).mean():.2f}R")
    exits = t.reason.value_counts(normalize=True) * 100
    out.append("Exits: " + ", ".join(f"{k.lower()} {v:.0f}%" for k, v in exits.items()))
    out.append(A.summary("Buys", t[t.side > 0]))
    out.append(A.summary("Sells", t[t.side < 0]))
    for year, g in t.groupby([x.year for x in t.time]):
        out.append(f"{year}: {len(g)} tr, win {(g.net > 0).mean() * 100:.0f}%, Rs {g.net.sum():,.0f}")
    return out


def main():
    if PERIOD not in ("tune", "final"):
        raise SystemExit("PERIOD must be tune or final")
    A.setup_telegram()
    data = load_kaggle(A.WATCHLIST)
    if PERIOD == "final":
        top_up(data)
        data = {s: df[df.index.date >= SPLIT - timedelta(days=30)] for s, df in data.items()}
        first_day, setups = SPLIT, [A.SETUP]
    else:
        data = {s: df[df.index.date < SPLIT] for s, df in data.items()}
        first_day, setups = None, ["A", "B"]
    data = {s: df for s, df in data.items() if len(df)}
    rows = A.all_trades(data, first_day)

    days = sorted({t["time"].date() for t in rows})
    if not days:
        raise SystemExit("No setups found. Check the data.")
    out = [f"SWEEP-SHIFT-GAP, {PERIOD.upper()}: {days[0]:%b %Y} to {days[-1]:%b %Y}, {len(data)} stocks",
           "After charges + slippage"]
    for setup in setups:
        t = A.portfolio(rows, setup)
        out += report(f"Setup {setup}", data, t)
        if not t.empty:
            t.drop(columns="at").to_csv(f"trades_{setup}_{PERIOD}.csv", index=False)
    out += ["", "Note: the stock list is today's large companies, so results lean optimistic."]
    text = "\n".join(out)
    print(text)
    for i in range(0, len(text), 3900):      # Telegram message size limit
        A.send(text[i:i + 3900])
    for setup in setups:
        path = f"trades_{setup}_{PERIOD}.csv"
        if os.path.exists(path):
            send_file(path)


if __name__ == "__main__":
    main()
