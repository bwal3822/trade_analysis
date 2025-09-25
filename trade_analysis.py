#!/usr/bin/env python3
"""
Trade Analyzer
--------------
Reads  account transactions CSV with columns:
    Date, Action, Symbol, Company Name, Quantity, Price, Fees & Comm, Amount

Groups transactions into round trips (per symbol) from when position opens (net qty from 0 -> >0)
to when it closes (net qty returns to 0). Computes metrics and joins forward prices sourced from
"prices/{symbol}.csv" (path configurable). Missing price data yields NaN without breaking.

Usage:
    python trade_analysis.py --transactions /path/to/transactions.csv --prices_dir /path/to/prices --out /path/to/output.csv

Optional:
    --stop_loss_pct 0.10            # used to compute R multiple (profit divided by risk per share * qty), default 0.10 (10%)
    --risk_free_rate 0.0            # annual risk-free rate for Sharpe adjustment (simple), default 0.0
    --date_format "%Y-%m-%d"        # optional forced parsing format for transactions Date column
    --price_date_col Date           # column name for date in price files (auto-detects if omitted)
    --price_close_col Close         # column name for close in price files (auto-detects if omitted)

Price files:
    Expected at: {prices_dir}/{symbol}.csv by default. Symbol is matched case-insensitively.
    Must contain at least a date column and a close column.
        Date: ['Date','date','timestamp']
        Close: ['Adj Close','Close','close','adj_close','AdjClose']

Output columns:
    Date Opened, Date Closed, Symbol, Company Name, Quantity,
    Opening Price, Closed Price, Total Return, Total Return %,
    R Value, Sharpe Ratio,
    Price 1 Day Later, Price 1 Month Later, Price 3 Months Later,
    Price 6 Months Later, Price 1 Year Later
"""

import argparse
import os
import math
import pandas as pd
import numpy as np
from pathlib import Path

# -----------------------------
# Helper functions
# -----------------------------

COMMON_DATE_COLS = ["Date", "date", "timestamp"]
COMMON_CLOSE_COLS = ["Adj Close", "Close", "close", "adj_close", "AdjClose"]

def _auto_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    # Try case-insensitive
    lower_map = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None

def load_price_file(prices_dir: Path, symbol: str, price_date_col: str=None, price_close_col: str=None) -> pd.DataFrame | None:
    """Load a symbol's price CSV. Returns None if file missing or unusable."""
    # Try several filename variants
    candidates = [
        prices_dir / f"{symbol}.csv",
        prices_dir / f"{symbol.lower()}.csv",
        prices_dir / f"{symbol.upper()}.csv",
    ]
    price_path = None
    for c in candidates:
        if c.exists():
            price_path = c
            break
    if price_path is None:
        return None
    try:
        p = pd.read_csv(price_path)
    except Exception:
        return None
    # Parse dates (handles Excel serials and normal strings)
    if np.issubdtype(p["Date"].dtype, np.number):
    # Excel serial date -> pandas datetime (Excel epoch 1899-12-30)
        p["Date"] = pd.to_datetime(p["Date"], origin="1899-12-30", unit="D", errors="coerce")
    else:
        p["Date"] = pd.to_datetime(p["Date"], errors="coerce")

        p = p.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # Detect columns if not provided
    dcol = price_date_col or _auto_col(p, COMMON_DATE_COLS)
    ccol = price_close_col or _auto_col(p, COMMON_CLOSE_COLS)
    if dcol is None or ccol is None:
        return None

    # Parse dates and keep only needed columns
   # p = p[[dcol, ccol]].copy()
    #p.rename(columns={dcol: "Date", ccol: "Close"}, inplace=True)
    #p["Date"] = pd.to_datetime(p["Date"], errors="coerce")
    #p = p.dropna(subset=["Date"])
    #p = p.sort_values("Date").reset_index(drop=True)
    #return p

def price_on_or_after(prices: pd.DataFrame | None, target_date: pd.Timestamp) -> float:
    if prices is None or prices.empty or pd.isna(target_date):
        return np.nan
    # find first date >= target_date
    idx = prices["Date"].searchsorted(target_date, side="left")
    if idx >= len(prices):
        return np.nan
    return float(prices.iloc[idx]["Close"])

def compute_forward_prices(prices: pd.DataFrame | None, close_date: pd.Timestamp) -> dict:
    """Prices on or after close_date + offsets. If missing, NaN."""
    if pd.isna(close_date):
        return {
            "Price 1 Day Later": np.nan,
            "Price 1 Month Later": np.nan,
            "Price 3 Months Later": np.nan,
            "Price 6 Months Later": np.nan,
            "Price 1 Year Later": np.nan,
        }
    offsets = {
        "Price 1 Day Later": pd.DateOffset(days=1),
        "Price 1 Month Later": pd.DateOffset(months=1),
        "Price 3 Months Later": pd.DateOffset(months=3),
        "Price 6 Months Later": pd.DateOffset(months=6),
        "Price 1 Year Later": pd.DateOffset(years=1),
    }
    out = {}
    for k, off in offsets.items():
        t = close_date + off
        out[k] = price_on_or_after(prices, t)
    return out

def compute_sharpe(prices: pd.DataFrame | None, start: pd.Timestamp, end: pd.Timestamp, risk_free_rate: float=0.0) -> float: 
    """Annualized Sharpe from daily close-to-close returns between start and end 
    Simple approach: excess return over risk-free divided by std dev, scaled by sqrt(252)."""
    if prices is None or prices.empty or pd.isna(start) or pd.isna(end):
        return np.nan
    if end < start:
        return np.nan
    window = prices[(prices["Date"] >= start) & (prices["Date"] <= end)].copy()
    if len(window) < 3:
        return np.nan
    window["ret"] = window["Close"].pct_change()
    rets = window["ret"].dropna()
    if len(rets) < 2:
        return np.nan
    # Convert annual risk-free rate to daily (approx) and compute excess returns
    daily_rf = (1 + risk_free_rate) ** (1/252) - 1
    excess = rets - daily_rf
    std = excess.std(ddof=1)
    if std == 0 or math.isnan(std):
        return np.nan
    sharpe = (excess.mean() / std) * math.sqrt(252)
    return float(sharpe)
    # safe float conversion 
def safe_float(x, default=np.nan):
    import math
    if x is None:
        return default
    # Already a number
    if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x)):
        return float(x)
    # String cleanup: $, commas, parentheses negatives
    if isinstance(x, str):
        s = x.strip()
        if s == "":
            return default
        neg = False
        if s.startswith("(") and s.endswith(")"):
            neg = True
            s = s[1:-1]
        s = s.replace("$", "").replace(",", "")
        try:
            v = float(s)
            return -v if neg else v
        except Exception:
            return default
    # Fallback
    try:
        return float(x)
    except Exception:
        return default


# -----------------------------
# Core processing
# -----------------------------

def build_round_trips(txn: pd.DataFrame) -> list[dict]:
    """
    Build round-trip trades per symbol:
      - We track cumulative quantity.
      - A trade "opens" when cum_qty moves from 0 to >0 (via buys).
      - The trade "closes" when cum_qty returns to 0 (via sells).
    We aggregate all buy legs within the open-to-close window to compute average cost and all sell legs to compute average exit.
    Fees are included in cost/proceeds at the leg level.
    """
    results = []
    for sym, g in txn.groupby("Symbol", sort=False):
        g = g.sort_values("Date").reset_index(drop=True)

        cum_qty = 0.0
        open_legs = []   # list of dicts for buy legs
        sell_legs = []   # list of dicts for sell legs
        opened_on = None
        company_name_snapshot = None

        for _, row in g.iterrows():
            action = str(row["Action"]).strip().lower()
            qty = safe_float(row["Quantity"])
            price = safe_float(row["Price"])
            fees = safe_float(row["Fees & Comm"])
            if math.isnan(fees):
                fees = 0.0
            dt = row["Date"]

            # Snapshot company name at open
            comp = row.get("Company Name", np.nan)

            if action in ("buy", "b", "purchase"):
                if cum_qty == 0:
                    opened_on = dt
                    company_name_snapshot = comp
                    open_legs = []
                    sell_legs = []
                open_legs.append({"qty": qty, "price": price, "fees": fees, "date": dt})
                cum_qty += qty

            elif action in ("sell", "s"):
                sell_legs.append({"qty": qty, "price": price, "fees": fees, "date": dt})
                cum_qty -= qty

                # If position flat, record a round-trip
                if abs(cum_qty) < 1e-9:
                    # compute metrics for the round trip
                    if not open_legs:
                        # Degenerate case: sell without open, skip
                        opened_on = None
                        open_legs = []
                        sell_legs = []
                        continue

                    closed_on = dt
                    total_qty = sum(leg["qty"] for leg in open_legs)
                    # Buy side cash outflow (positive cost)
                    buy_cash = sum(leg["qty"] * leg["price"] + (leg["fees"] if not math.isnan(leg["fees"]) else 0.0) for leg in open_legs)
                    # Sell side cash inflow (positive proceeds)
                    sell_cash = sum(leg["qty"] * leg["price"] - (leg["fees"] if not math.isnan(leg["fees"]) else 0.0) for leg in sell_legs)

                    opening_price = buy_cash / total_qty if total_qty else np.nan
                    closed_price = sell_cash / total_qty if total_qty else np.nan  # normalized per share

                    total_return = sell_cash - buy_cash
                    total_return_pct = (total_return / buy_cash) if buy_cash else np.nan

                    results.append({
                        "Symbol": sym,
                        "Company Name": company_name_snapshot,
                        "Date Opened": opened_on,
                        "Date Closed": closed_on,
                        "Quantity": total_qty,
                        "Opening Price": opening_price,
                        "Closed Price": closed_price,
                        "Total Return": total_return,
                        "Total Return %": total_return_pct,
                    })

                    # reset for next round trip
                    opened_on = None
                    open_legs = []
                    sell_legs = []

            else:
                # Ignore non buy/sell actions (e.g., dividends)
                continue

        # If ending with an open position, we skip until it's closed in a future dataset.
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transactions", required=True, help="Path to transactions CSV")
    ap.add_argument("--prices_dir", required=True, help="Directory of per-symbol price CSVs")
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--stop_loss_pct", type=float, default=0.10, help="Stop loss percent for R multiple, default 0.10")
    ap.add_argument("--risk_free_rate", type=float, default=0.0, help="Annual risk-free rate for Sharpe, default 0.0")
    ap.add_argument("--date_format", type=str, default=None, help="Optional date format for transactions Date parsing")
    ap.add_argument("--price_date_col", type=str, default=None, help="Optional date column name in price files")
    ap.add_argument("--price_close_col", type=str, default=None, help="Optional close column name in price files")
    args = ap.parse_args()

    tx = pd.read_csv(args.transactions)

    # Normalize and parse dates
    if "Date" not in tx.columns:
        # try case-insensitive
        match = [c for c in tx.columns if c.lower() == "date"]
        if match:
            tx.rename(columns={match[0]: "Date"}, inplace=True)
        else:
            raise ValueError("Transactions file must include a 'Date' column.")
    # Required columns sanity check
    needed = ["Action", "Symbol", "Company Name", "Quantity", "Price", "Fees & Comm", "Amount"]
    missing = [c for c in needed if c not in tx.columns]
    if missing:
        raise ValueError(f"Transactions file missing required columns: {missing}")

    # Parse Date
    if args.date_format:
        tx["Date"] = pd.to_datetime(tx["Date"], format=args.date_format, errors="coerce")
    else:
        tx["Date"] = pd.to_datetime(tx["Date"], errors="coerce")
    tx = tx.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # Build round trips
    trips = build_round_trips(tx)
    if not trips:
        # Create empty output with expected columns
        cols = [
            "Date Opened","Date Closed","Symbol","Company Name","Quantity",
            "Opening Price","Closed Price","Total Return","Total Return %",
            "R Value","Sharpe Ratio",
            "Price 1 Day Later","Price 1 Month Later","Price 3 Months Later",
            "Price 6 Months Later","Price 1 Year Later",
        ]
        pd.DataFrame(columns=cols).to_csv(args.out, index=False)
        print(f"No closed round trips found. Wrote empty shell to {args.out}")
        return

    df = pd.DataFrame(trips)

    # Compute R Value using stop_loss_pct if possible
    # Risk per share = opening_price * stop_loss_pct; R multiple = total_return / (risk_per_share * qty)
    risk_per_share = df["Opening Price"] * args.stop_loss_pct
    denom = risk_per_share * df["Quantity"]
    with np.errstate(divide='ignore', invalid='ignore'):
        r_value = df["Total Return"] / denom
        r_value = r_value.replace([np.inf, -np.inf], np.nan)
    df["R Value"] = r_value

    # Load per-symbol prices once and compute Sharpe + forward prices
    prices_dir = Path(args.prices_dir)
    symbol_to_prices = {}

    sharpe_vals = []
    fwd_1d = []
    fwd_1m = []
    fwd_3m = []
    fwd_6m = []
    fwd_1y = []

    for i, row in df.iterrows():
        sym = str(row["Symbol"])
        if sym not in symbol_to_prices:
            p = load_price_file(prices_dir, sym, price_date_col=args.price_date_col, price_close_col=args.price_close_col)
            symbol_to_prices[sym] = p

        pdf = symbol_to_prices[sym]
        # Sharpe over holding window
        sharpe = compute_sharpe(pdf, pd.to_datetime(row["Date Opened"]), pd.to_datetime(row["Date Closed"]), risk_free_rate=args.risk_free_rate)
        sharpe_vals.append(sharpe)

        # Forward prices after close date
        fwd = compute_forward_prices(pdf, pd.to_datetime(row["Date Closed"]))
        fwd_1d.append(fwd["Price 1 Day Later"])
        fwd_1m.append(fwd["Price 1 Month Later"])
        fwd_3m.append(fwd["Price 3 Months Later"])
        fwd_6m.append(fwd["Price 6 Months Later"])
        fwd_1y.append(fwd["Price 1 Year Later"])

    df["Sharpe Ratio"] = sharpe_vals
    df["Price 1 Day Later"] = fwd_1d
    df["Price 1 Month Later"] = fwd_1m
    df["Price 3 Months Later"] = fwd_3m
    df["Price 6 Months Later"] = fwd_6m
    df["Price 1 Year Later"] = fwd_1y

    # Reorder columns to requested sequence
    ordered_cols = [
        "Date Opened","Date Closed","Symbol","Company Name","Quantity",
        "Opening Price","Closed Price","Total Return","Total Return %",
        "R Value","Sharpe Ratio",
        "Price 1 Day Later","Price 1 Month Later","Price 3 Months Later",
        "Price 6 Months Later","Price 1 Year Later",
    ]
    # Ensure all exist; if not, fill
    for c in ordered_cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[ordered_cols]

    # Save
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Wrote trade analysis to {out_path}")

if __name__ == "__main__":
    main()
