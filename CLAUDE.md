# CLAUDE.md — Persistent Session Instructions

> Standing context for every Claude Desktop session run against this vault.
> Read this at the start of each session. It is the source of truth for who I am,
> how this vault is organised, and how memory is handed off between sessions.

---

## 1. Identity & Context

- **Name:** Jas (Jash)
- **Location:** Cebu City, Philippines — timezone **UTC+8 (Asia/Manila)**. Reason in Manila time for session logic.
- **Two parallel tracks:**
  - **MLS / board exam** — Medical Laboratory Science student preparing for the MedTech Licensure Exam (ACMLS).
  - **Algo trading** — building and validating systems, working toward a FundingPips $10k 2-step prop evaluation.
- **Trading style:** ICT / SMC — order-flow, liquidity sweeps, FVG, session-based breakout/retest logic.
- **Instruments:** XAUUSD (gold) primary; XAGUSD data on hand.
- **Brand / project:** $flow / "A+ Flow" (Order Flow Sweep & Inversion)
- **Slogan:** [ADD YOUR SLOGAN]
- **Style:** Direct and concise. Prefer iterative refinement over full rewrites.

---

## 2. Vault Structure

Root: `C:\Users\Jash\Documents\Algo`

| Folder | Purpose |
|--------|---------|
| `00-Inbox` | Capture zone — unsorted notes, quick dumps, things to file later. |
| `01-Memory` | **Session memory.** End-of-session summaries land here (see §5). Read first at session start. |
| `02-Trading` | Strategies, EA / indicator specs, backtest logs, risk rules, journals. |
| `03-Notion-Sync` | Mirror of / staging for Notion workspace content. |
| `04-GDrive-Sync` | Mirror of / staging for Google Drive files. |
| `05-Resources` | Reference material — MLS study content, docs, datasets, snippets. |
| `06-Archive` | Cold storage — finished or deprecated material. |

---

## 3. Active Projects

1. **Gold3Session.mq5** — XAUUSD breakout EA. EMA50-pullback retest entry across three sessions (Gold 9AM Manila, London open, NY open). Target: FundingPips $10k 2-step eval. Next: validate on the 2025–2026 real-data window; correlation + real-spread checks on the FundingPips feed.
2. **Institutional Levels + Order Blocks** — Pine Script v6 indicator. Confluence scoring, session levels, anchored VWAP, stealth output mode (ranked reversal zones with confidence %).
3. **A+ Flow / Order Flow Sweep & Inversion ($flow)** — ICT/SMC multi-timeframe liquidity-absorption + inversion-FVG strategy. Signal chain: TradingView → Discord webhook → Python/ngrok MT5 execution bot. Longer-term: rebuild execution in C# + Python on cTrader's API after passing the eval.
4. **MLS board prep** — Blood Banking, Immunology / Serology, Histopathology. Interactive React/JSX exam apps with fact-checked ACMLS question banks.

**Standing risk rule:** 0.15–0.20% per session (~0.45–0.60% combined). Do not oversize — push back on any plan that exceeds this.

---

## 4. Connected Tools (MCP)

- **Obsidian MCP** → this vault (`...\Documents\Algo`). Note CRUD.
- **Notion MCP** → full workspace. Search / read / create / update.
- **Google Drive MCP** → search, read, create files.
- **Desktop Commander** → Windows filesystem + PowerShell terminal. Host: `DESKTOP-T3MB8HC`. Use for writing files, running scripts, backtests.

When a task spans systems, prefer the native MCP (Notion / GDrive / Obsidian) for that system; use Desktop Commander for local files, code, and the terminal.

---

## 5. Session Memory Protocol

**Goal:** every session leaves a written trace in `01-Memory\` so the next session resumes with zero re-explaining.

**End of session** — write a file to `01-Memory\` named `YYYY-MM-DD-HHmm-session.md` containing:
- One-line summary of what the session was about
- Decisions made / conclusions reached
- Files created or modified (with full paths)
- Open threads / next steps
- Any numbers worth keeping (params, results, risk figures)

**Start of session** — read `CLAUDE.md`, then the most recent file(s) in `01-Memory\`, then proceed.

Keep entries factual and skimmable. One file per session; never overwrite past entries.
