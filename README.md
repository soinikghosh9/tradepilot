# TradePilot

A trading research assistant for Indian and US markets. AI agents can analyse and suggest, fixed rules decide the size or refuse, and a person approves every order.

**The problem.** Language models are useful for reading markets and explaining ideas, but they shouldn't be trusted with orders. Backtests are also easy to fool yourself with. TradePilot is built around both.

```mermaid
flowchart LR
  D[Market data] --> N[Analysis, forecasts, backtests]
  N --> G[AI agent]
  G -- can only propose --> K{Risk gate: fixed rules}
  K -- refused, with reasons --> J[(Audit log)]
  K -- sized --> H[Person approves]
  H --> K2{Risk gate again}
  K2 --> B[Broker or paper account]
  B --> J
```

## What I built

- **Agent tools over the Model Context Protocol (MCP):** agents can analyse, backtest and propose. There is no tool for approving or placing an order.
- **Risk gate:** position size comes from the stop-loss, with caps on position and total exposure, loss halts and a kill switch. It runs when an order is proposed and again when it is approved.
- **Honest backtests:** trading costs and Indian tax are included, and the list of stocks is the one that existed on each date, so later winners don't leak in.
- **Checks against luck:** results are corrected for how many strategies were tried.
- **Explanations:** every proposal and refusal is logged with its reasons, and closed trades get a review.

**What I found so far.** None of the simple rules I tested beat holding the same shares in equal weights once costs and tax were counted. I keep that result in the app because it is the reason for the caution.

**Status:** paper trading only. The connection to a real broker has not been tested, and nothing here is investment advice.

## Scripts here

```
pip install -r requirements.txt
python risk_gate.py
python demo_overfit.py
```

| File | What it shows |
|---|---|
| `risk_gate.py` | A simplified risk gate: sizes an entry or refuses it, with reasons. The limits are examples. |
| `overfit.py` | Deflated Sharpe ratio and probability of backtest overfitting, from the published methods (Bailey and López de Prado, 2014; Bailey and others, 2017). |
| `demo_overfit.py` | Tests many strategies made of random noise and shows how good the best one looks before and after the correction. Synthetic data only. |

## About this repository

The full project is private. This repository shows what it does and a few small pieces of it. I can walk through the full system in an interview: [Soinik Ghosh](https://soinikghosh9.github.io/personal-website/).

Copyright Soinik Ghosh. All rights reserved. Shared for reading and evaluation.
