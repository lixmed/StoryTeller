# 📊 Financial AI Agent

An Arabic-first conversational financial assistant that fuses **real-time market data ingestion**, a **Retrieval-Augmented Generation (RAG) pipeline**, and a **predictive machine learning model** into a single system — built to give Arabic-speaking users institutional-grade financial context without a language barrier.

> 🎓 Graduation Project (DEPI — Digital Egypt Pioneers Initiative), July 2026

---

## ✨ What it does

Ask it about gold prices, currency exchange rates, or economic news in Egypt and globally, and get a grounded, context-aware answer in fluent Arabic — backed by live data, not model guesswork. Ask about a specific stock, and it blends a machine-learning "buy probability" signal into the conversation alongside the macro picture.

---

## 🧩 Architecture

```
                ┌─────────────────────┐
                │   Data Ingestion     │
                │  (yfinance, scraping,│
                │   NewsAPI)            │
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │  HuggingFace Embed.  │  (BAAI/bge-m3, local)
                └──────────┬───────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ PostgreSQL + pgvector│  (vector store + chat history)
                └──────────┬───────────┘
                           │
                ┌──────────┴───────────┐
                ▼                       ▼
      ┌──────────────────┐   ┌───────────────────────┐
      │  RAG Retriever     │   │  ML Prediction Service │
      │  (MMR search)       │   │  (XGBoost ensemble)     │
      └──────────┬─────────┘   └───────────┬────────────┘
                 └─────────────┬────────────┘
                                ▼
                   ┌─────────────────────────┐
                   │  Groq + Llama-3.3-70B     │
                   │  (Arabic financial advisor│
                   │   persona, prompt rules)  │
                   └─────────────┬────────────┘
                                 ▼
                     ┌───────────────────┐
                     │ Streamlit Chat UI   │
                     │  (app.py) / CLI      │
                     │  (main.py)            │
                     └───────────────────┘
```

---

## 🔑 Key Components

### 1. Real-Time Data Ingestion (`ingestion.py`)
- **FX rates**: fetched via `yfinance`; currencies without a direct EGP pair are computed as cross-rates through USD.
- **Egyptian gold prices**: live-scraped via `BeautifulSoup` from a local market index (Isagha), with a two-level fallback — last cached price, then a derived estimate from global gold futures — so the system never returns "no data."
- **Financial news**: pulled from NewsAPI and auto-tagged by topic (gold / forex / macro).
- All snapshots are cached locally and pushed into the vector store as chunked, metadata-rich documents.

### 2. RAG Pipeline (`rag_chain.py`, `database.py`)
- **Vector store**: PostgreSQL + `pgvector`, so retrieval and chat history live in the same database.
- **Embeddings**: `BAAI/bge-m3` served locally via HuggingFace — no external embedding API, lower cost, better data privacy, strong multilingual (Arabic/English) semantic search.
- **Retrieval**: MMR search filtered by asset/topic metadata to keep context tightly relevant.
- **LLM**: Groq's LPU inference running `Llama-3.3-70b-versatile` for near-instant responses.
- **Prompting**: strict role-prompting (senior financial-advisor persona), scope guardrails (refuses non-financial questions), and formatting rules — including a fix for Arabic RTL / English LTR clashes by wrapping numbers and tickers in brackets.
- **Session memory**: `RunnableWithMessageHistory` backed by Postgres, so the assistant keeps conversational context.

### 3. Predictive ML Model (`financial_advisor.ipynb`)
- **Universe**: 40 large-cap US stocks across 7 sectors.
- **Features**: 30+ engineered signals — RSI, MACD, Bollinger Bands, ATR, OBV, volatility regimes, cross-sectional rank features, sector-relative returns, plus market context (SPY momentum, VIX).
- **Target**: probability that a stock moves +5% within the next 10 trading days.
- **Validation rigor**:
  - Walk-forward train/validation/test split with an embargo period between folds to prevent leakage
  - A volatility-adjusted target variant was tested and rejected after underperforming the simpler target out-of-sample
  - Ablation testing on hand-engineered interaction features (kept only what proved non-noise)
  - A LightGBM ensemble blend was tested for diversity; the gain was within noise, so the final model stayed XGBoost-only
- **Backtest**: realistic transaction costs, position caps, and Sharpe / Sortino / Calmar / max-drawdown reporting. The capped strategy posted a Sharpe of ~1.46 vs. ~1.20 for a SPY buy-and-hold benchmark over the out-of-sample window.
- **Serving**: the trained ensemble, feature list, and decision thresholds are persisted with `joblib` and served through a local `/predict` API that `rag_chain.py` calls to enrich chat answers with live buy-probability scores.

### 4. Interfaces
- **`app.py`** — Streamlit web chat UI (Arabic RTL layout, sidebar data-refresh button, session-based chat).
- **`main.py`** — CLI chat loop with `/ingest` command for manual data refresh, plus `--ingest-only` and `--skip-ingestion` flags for scripted/automated runs.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq API — Llama-3.3-70B-Versatile |
| Embeddings | HuggingFace `BAAI/bge-m3` (local) |
| Vector store / DB | PostgreSQL + `pgvector` |
| Orchestration | LangChain (`langchain-core`, `langchain-groq`, `langchain-postgres`) |
| Data sources | `yfinance`, `BeautifulSoup`, NewsAPI |
| ML | XGBoost, LightGBM (optional), scikit-learn |
| Frontend | Streamlit |
| Config | `python-dotenv` |

---

## 📁 Project Structure

```
.
├── main.py                  # CLI entry point / chat loop
├── app.py                   # Streamlit web UI
├── financial_advisor.ipynb  # ML model research & training notebook
└── src/
    ├── config.py             # Settings loaded from .env
    ├── database.py           # PGVector store, embeddings, chat history
    ├── ingestion.py          # Real-time data collection & vectorization
    └── rag_chain.py          # RAG chain, prompting, ML prediction bridge
```

---

## ⚙️ Setup

### Prerequisites
- Python 3.12+
- A running PostgreSQL instance with the `pgvector` extension available
- API keys: Groq (required), NewsAPI (optional, enables news ingestion)

### Installation

```bash
git clone https://github.com/lixmed/AIAdvisor.git
cd AIAdvisor
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
# LLM
GROQ_API_KEY=your_groq_key
GROQ_MODEL=llama-3.3-70b-versatile
LLM_TEMPERATURE=0.1

# Optional
OPENAI_API_KEY=
NEWS_API_KEY=your_newsapi_key

# Database
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=financial_ai
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_ADMIN_DB=postgres

# RAG
EMBEDDING_MODEL=BAAI/bge-m3
PGVECTOR_COLLECTION=financial_market_knowledge
CHAT_HISTORY_TABLE=financial_chat_history
RETRIEVER_K=6
RETRIEVER_FETCH_K=18
CHUNK_SIZE=900
CHUNK_OVERLAP=120

# Data sources
EGYPT_GOLD_PRICE_URL=https://www.isagha.com/prices
YAHOO_GOLD_TICKER=GC=F
GLOBAL_NEWS_QUERY=(gold OR forex OR inflation OR "emerging markets" OR Egypt)
LOCAL_GOLD_PREMIUM_FACTOR=1.04
REQUEST_TIMEOUT=20
```

### Run

**Web UI:**
```bash
streamlit run app.py
```

**CLI:**
```bash
python main.py                 # normal chat session
python main.py --ingest-only   # refresh data and exit
python main.py --skip-ingestion  # skip startup data refresh
```

**Train / explore the ML model:**
```bash
jupyter notebook financial_advisor.ipynb
```

---

## 🗺️ Roadmap

- Expand asset coverage to the Egyptian Stock Exchange (EGX) and crypto markets
- Automated price-trigger alerts (push/email)
- Portfolio-level risk assessment and rebalancing recommendations

---

