
# Trade Analysis Script (README)

## Quick Start
1. Put your transactions CSV somewhere accessible, for example:
   `~/data/transactions.csv`

   Required columns (case-insensitive ok, but these names are preferred):
   - Date
   - Action  (buy/sell)
   - Symbol
   - Company Name
   - Quantity
   - Price
   - Fees & Comm
   - Amount

2. Put per-symbol price CSVs in a folder, one file per symbol, for example:
   `~/data/prices/aapl.csv`, `~/data/prices/tsla.csv`

   Each price file must include a date column and a close column.
   The script auto-detects common names like "Date" or "Adj Close"/"Close".

3. Run:
```bash
python trade_analysis.py \
  --transactions ~/data/transactions.csv \
  --prices_dir ~/data/prices \
  --out ~/data/trade_analysis_output.csv \
  --stop_loss_pct 0.10 \
  --risk_free_rate 0.00
```

## Notes
- Round trips are computed per symbol using net position logic:
  a trade opens when cum qty goes from 0 to >0, and closes when it returns to 0.
- Opening Price and Closed Price are cash-normalized per share (fees included).
- Total Return includes fees on both sides.
- R Value uses your stop_loss_pct: R = Profit / (OpeningPrice * stop_loss_pct * Quantity).
- Sharpe Ratio uses daily close-to-close returns between Date Opened and Date Closed;
  it needs price data for that window; otherwise NaN.
- Forward prices after close date are based on the first available price on or after each target date.
- Missing price files or dates produce NaN, by design.
