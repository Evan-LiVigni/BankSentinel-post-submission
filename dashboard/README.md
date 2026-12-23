# BankSentinel dashboard

React front end for BankSentinel, built with HeroUI v3 (`@heroui/react`), Tailwind CSS v4 and Recharts. It talks to the Flask API in `app/app.py`, which scores banks live from the FDIC BankFind Suite API.

## Views

| View | What it shows |
|---|---|
| Overview | Banks in each risk band this quarter, how often each band failed on the 2015–2025 test, headline test metrics |
| Bank lookup | Live search of active FDIC banks; failure probability, band, percentile, SHAP drivers, six-quarter trends, ratios vs. the median bank |
| Sweep portfolio | Partner banks in a cash sweep program with editable balances: cash above the $250,000 FDIC limit, uninsured cash at High/Critical banks, suggested moves. Saved in the browser |
| Model performance | Overfitting check (in-sample vs. validation vs. locked test), model vs. CAMEL-lite and Texas-ratio benchmarks with bootstrap CIs, recall by year, band outcomes, SHAP importance, version 2 vs. version 1 |
| Backtest | Every bank that failed 2015–2025: best rank before failure, warning lead time, flagged or missed |

## Run it

One server (Flask serves the built dashboard):

```
pip install -r requirements.txt
cd dashboard && npm install && npm run build && cd ..
python app/app.py              # open http://127.0.0.1:5000/dashboard/
```

On a Mac, port 5000 is often taken by AirPlay Receiver. Use another port: `PORT=5001 python app/app.py`.

While editing the front end, run both servers; Vite proxies `/api` to Flask on port 5000:

```
python app/app.py
cd dashboard && npm run dev     # open http://localhost:5173/dashboard/
```

## API endpoints used

| Endpoint | Purpose |
|---|---|
| `GET /api/model` | Model metadata, band cutoffs, test metrics, backtest cases |
| `GET /api/performance` | Result tables from `results/tables/` (added for the dashboard) |
| `GET /api/search?q=` | Live FDIC institution search (falls back to the offline snapshot) |
| `GET /api/bank/<cert>` | Live call reports for one bank, scored and explained |

## HeroUI Pro

The dashboard uses the free HeroUI v3 components. HeroUI Pro (`@heroui-pro/react`) needs a paid license: run `npx heroui-pro login` then `npx heroui-pro install`, and add `@import "@heroui-pro/react/css";` after `@import "@heroui/styles";` in `src/index.css`. Its KPI, Sidebar and chart components could then replace the hand-built ones in `src/components/ui.tsx` and the Recharts charts.

## Files

- `src/App.tsx`: layout, navigation, dark mode
- `src/api.ts`: typed API client
- `src/views/`: one file per view
- `src/components/ui.tsx`: KPI cards, panels, band chips, shared chart styling
- `src/watchlist.ts`, `src/sample.ts`: sweep portfolio state and the demo program
