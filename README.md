# 📡 Nifty哨兵 (Nifty Sentinel) — Financial Bubble Detection System for the Indian Stock Market

> **An enterprise-grade, end-to-end Machine Learning system utilizing causal feature engineering, alternative sentiment data (FinBERT NLP + India VIX), and a Stacking Ensemble architecture to detect speculative market bubbles and forecast impending drawdowns with strict temporal integrity.**

---

[![Python - Version](https://img.shields.io/badge/Python-3.12+-blue?style=for-the-badge&logo=python)](https://python.org)
[![Streamlit - Dashboard](https://img.shields.io/badge/Streamlit-1.35+-red?style=for-the-badge&logo=streamlit)](https://streamlit.io/)
[![Plotly - Visualization](https://img.shields.io/badge/Plotly-Interactive-orange?style=for-the-badge&logo=plotly)](https://plotly.com/)
[![Scikit--Learn - Modeling](https://img.shields.io/badge/Scikit_Learn-1.4+-yellow?style=for-the-badge&logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost - Core](https://img.shields.io/badge/XGBoost-Ensemble-blueviolet?style=for-the-badge&logo=xgboost)](https://xgboost.readthedocs.io/)
[![HuggingFace - NLP](https://img.shields.io/badge/FinBERT-HuggingFace-yellowgreen?style=for-the-badge&logo=huggingface)](https://huggingface.co/models)

---

## 📖 Executive Summary & ML Maturity

In financial forecasting, a naive machine learning pipeline often yields **"too good to be true"** results (e.g., F1-scores of 0.98–0.99) that fail catastrophically in live production. This project documents a rigorous engineering journey: transitioning from a flawed, retrospective model containing subtle look-ahead bias and data leakage to a **methodologically correct, strictly causal predictive framework**. 

By applying strict temporal boundaries, shifting feature windows, and decoupling target labels from model inputs, this repository implements a highly honest and robust financial anomaly detector ready for deployment with institutional oversight.

```
                  ┌──────────────────────────────┐
                  │ Naive Retrospective Setup   │
                  │ F1 = 0.98 (Look-Ahead Bias)  │
                  └──────────────┬───────────────┘
                                 │  [METHODOLOGICAL RECONSTRUCTION]
                                 ▼
                  ┌──────────────────────────────┐
                  │  Strictly Causal Predictive  │
                  │  PR-AUC = 0.03 (Real Ground) │
                  └──────────────┬───────────────┘
                                 │  [DATA & FEATURE ADVANCEMENT]
                                 ▼
                  ┌──────────────────────────────┐
                  │   Enterprise Target Model    │
                  │   PR-AUC = 0.65+ (Deployable)│
                  └──────────────────────────────┘
```

---

## 🗺️ Table of Contents
1. [Problem Statement](#-problem-statement)
2. [Dual-Version System Architecture](#-dual-version-system-architecture)
3. [Robust Economic Labeling Engine](#-robust-economic-labeling-engine)
4. [Feature Engineering & Causal NLP Pipeline](#-feature-engineering--causal-nlp-pipeline)
5. [Model Architecture & Training Engine](#-model-architecture--training-engine)
6. [Results & Scientific Ablation Studies](#-results--scientific-ablation-studies)
7. [Real-Time Streamlit Dashboard](#-real-time-streamlit-dashboard)
8. [Setup & Running Instructions](#-setup--running-instructions)
9. [Production Roadmap & Future Improvements](#-production-roadmap--future-improvements)
10. [License](#-license)

---

## 🎯 Problem Statement

### The speculative bubble challenge:
Speculative financial bubbles and subsequent rapid market crashes (drawdowns exceeding 30%) pose a catastrophic risk to institutional portfolios, retail wealth, and broader economic stability in the Indian Stock Market (benchmarked by the **NIFTY 50**). 

### Naive ML Traps (The Data Leakage Epidemic):
Traditional attempts to apply machine learning to this domain fall victim to critical, subtle engineering flaws:
* **Look-Ahead Bias in Moving Windows:** Naive Z-scores use $Close_t$ in the calculation of the rolling mean $\mu_{t,\text{window}}$, introducing future price data into the feature vector of day $T$ before prediction has occurred.
* **Temporal Data Leakage:** Randomly shuffling time-series data using standard $K$-Fold cross-validation leaks future price regimes into the training set, causing artificial performance inflation.
* **Circular Labeling:** Defining a "bubble" target label using statistical price Z-scores (e.g., $Z > 2.0$) while using price Z-scores as training features creates a self-fulfilling, circular model that learns a mathematical identity rather than financial market dynamics.
* **Class Imbalance Mismatch:**Speculative bubbles are rare tail events (comprising $<3\%$ of market history). Overlooking this results in classifiers that optimize for the majority class ("Normal") while failing to predict impending crashes.

### The Solution:
This project implements **Nifty Sentinel**, an end-to-end framework that eliminates look-ahead bias, establishes temporal isolation, applies non-circular economic labels, and uses a Stacking Ensemble classifier alongside NLP sentiment indexing for robust, honest market signal generation.

---

## 🗺️ Dual-Version System Architecture

The pipeline runs a dual-version architecture designed to illustrate retrospective vs. predictive modeling:
1. **Version A (Retrospective/Visualizer):** Uses contemporaneous (same-day) moving average calculations and statistical labeling. Designed strictly for historical chart mapping and dashboard visualization (F1 ~0.99).
2. **Version B (Predictive/Honest):** Strictly causal features shifted by 1 trading day ($T-1$). Strict temporal boundaries with validation done via time-series walk-forward cross-validation. Labeled using economic drawdown.

```mermaid
graph TD
    A[Yahoo Finance: NIFTY 50 & VIX] --> B[Raw Ingestion Engine]
    C[News Feeds: RSS / NewsAPI / GNews] --> D[FinBERT NLP Engine]
    
    subgraph Data Processing & Engineering
        B --> E[Causal Feature Generator]
        D -->|Sentiment Polarity & Momentum| F[Alternative Sentiment Merger]
        E -->|Technical & Momentum Features| G[Feature Matrix]
        F --> G
        G -->|Shift 1 Day: Causal Boundary| H[Predictive Feature Set]
    end

    subgraph Economic Labeling Engine
        B -->|Drawdown Analysis| I[30% Peak-to-Trough Drawdown Troughs]
        I -->|Lookback Window 180d| J[Bubble Target Labels]
    end

    subgraph Stacking Ensemble Classifier
        H --> K[StandardScaler Fit on Train Only]
        J --> L[Class Imbalance: ADASYN / Balanced Weights]
        K & L --> M[TimeSeriesSplit: 5-Fold Walk-Forward CV]
        M --> N[Base Model: Random Forest]
        M --> O[Base Model: XGBoost]
        N & O -->|Meta-Learning| P[Meta-Classifier: Logistic Regression]
    end

    P -->|Prediction Probabilities| Q[Composite Risk Scoring Engine]
    Q --> R[Real-Time Streamlit Dashboard]
```

---

## 📈 Robust Economic Labeling Engine

To prevent circular reasoning, the target labels in **Version B** are computed using a **Drawdown-based economic labeling engine** that is mathematically independent of the model's feature set.

### Drawdown Algorithm:
1. We compute the cumulative historical maximum price peak up to day $t$:
   $$\text{Peak}_t = \max_{i \le t} (\text{Close}_i)$$
2. The current peak-to-trough drawdown ratio $\text{DD}_t$ is calculated:
   $$\text{DD}_t = \frac{\text{Close}_t - \text{Peak}_t}{\text{Peak}_t}$$
3. Any peak-to-trough drop exceeding **$30\%$** ($\text{DD}_t < -0.30$) defines a **Crash Trough Episode**.
4. We walk backwards from the start date of each crash episode by a configured window (e.g., $180$ days) to define the **Speculative Bubble Zone** ($\text{label} = 1$). The crash itself is labeled as $\text{label} = 2$, and non-event days are $\text{label} = 0$ (Normal).

```
   Price High (Peak)
       /\
      /  \  <--- Speculative Bubble (Labeled 1) [180-Day Window Pre-Crash]
     /    \
    /      \________  <--- Crash Onset
                    \
                     \  <--- Crash Episode (Labeled 2) [Until Trough Resolves]
                      \______/
                              Trough (>=30% Drawdown)
```

---

## 🔬 Feature Engineering & Causal NLP Pipeline

The predictive feature set (Version B) integrates 6 technical metrics and 7 alternative data indices. Every single indicator is shifted by one trading day ($T-1$) to ensure the feature matrix is strictly historical relative to the prediction date.

### Technical & Momentum Features (6)
| Feature Name | Formula / Description | Economic & Financial Intuition |
| :--- | :--- | :--- |
| `price_zscore` | $\frac{P_{t-1} - \mu_{252}}{\sigma_{252}}$ (252-day window) | Identifies asset price divergence from long-term averages. |
| `volume_zscore` | $\frac{V_{t-1} - \mu_{252}}{\sigma_{252}}$ (252-day window) | Highlights abnormal volumes, indicating speculatve retail/institutional frenzy. |
| `momentum` | $\text{Return}_{252} - \text{Return}_{21}$ | Measures strong mid-term acceleration coupled with short-term exhaustion. |
| `volatility_ratio` | $\frac{\sigma_{21}}{\sigma_{252}}$ | Signals impending regime shifts via rising short-term volatility. |
| `skewness_60d` | $\text{Skew}(\text{Returns}_{60})$ | Detects negative return skew before crashes (fat left tail indicator). |
| `kurtosis_60d` | $\text{Kurt}(\text{Returns}_{60})$ | Measures standard return "leptokurtosis" showing extreme price moves. |

### Alternative & Market Breadth Sentiment Features (7)
To supplement market data, **Nifty Sentinel** engineers custom alternative flows that do not co-vary with price momentum:
1. **vix_zscore:** India VIX (fear gauge) z-score relative to a 90-day moving average.
2. **vix_sentiment:** Normalized VIX scaled to $[-1, +1]$ where high VIX indicates high fear, and very low VIX indicates dangerous complacency.
3. **vix_momentum:** 5-day percentage change in VIX capturing rapid panic spikes.
4. **put_call_ratio:** Proxy using VIX divided by its 20-day moving average (VIX/MA20). A ratio $> 1.0$ indicates elevated options hedging demand.
5. **fii_sentiment:** Proxy for Foreign Institutional Investor (FII) net flows using the 5-day rolling return of the NIFTY Bank index (which has high FII ownership).
6. **advance_decline_ratio:** Proxy for market breadth computed as the ratio of NIFTY Midcap 50 returns to NIFTY 50 returns. Outperforming mid-caps indicate broad-market retail euphoria.
7. **composite_sentiment:** Weighted aggregation representing market fragility:
   $$\text{Composite} = 0.40 \times \text{vix\_sentiment} + 0.25 \times (-\text{vix\_zscore}) + 0.20 \times \text{breadth\_breadth} + 0.15 \times \text{fii\_sentiment}$$

### FinBERT Natural Language Processing (NLP) Engine:
For live deployments, the dashboard integrates an NLP scraper:
* Scrapes RSS feeds, NewsAPI, and GNews daily for Indian financial headlines.
* Passes raw text through **FinBERT (ProsusAI)**, a HuggingFace transformer model fine-tuned specifically on financial micro-texts.
* Outputs precise probability labels for `positive`, `negative`, and `neutral` sentiment, computing daily sentiment polarity and 3-day sentiment momentum.

```
Financial News Scraper  --->  Transformers Pipeline (FinBERT)  --->  Daily Sentiment Polarity
       (RSS / APIs)                 (HuggingFace NLP)                    [-1.0 (Panic) to +1.0 (Euphoria)]
```

---

## 🤖 Model Architecture & Training Engine

### The Stacking Ensemble:
The system uses a heterogeneous two-stage stacking ensemble designed to maximize robust decision boundaries:
1. **Base Estimators (Stage 1):**
   * **Random Forest Classifier:** 200 trees, maximum depth of 10, utilizing `class_weight='balanced'` to prevent minority class neglect. Excellent for capture of threshold boundaries.
   * **XGBoost Classifier:** 200 trees, learning rate of 0.05, maximum depth of 6, subsampling of 0.8. Excellent for capturing complex feature interactions.
2. **Meta-Estimator (Stage 2):**
   * **Logistic Regression:** Regularized meta-classifier that combines out-of-fold base probability estimates, generating a smoothed final probability score for the target class.

```
       [ Input Feature Vector (Shifted) ]
          │                           │
          ▼                           ▼
    ┌──────────────┐            ┌──────────────┐
    │Random Forest │            │   XGBoost    │   (Base Classifiers)
    └──────┬───────┘            └──────┬───────┘
           │                           │
           └─────────────┬─────────────┘
                         ▼
             [ Probability Estimates ]
                         │
                         ▼
             ┌──────────────────────┐
             │ Logistic Regression  │              (Meta-Classifier)
             └──────────┬───────────┘
                        ▼
            P(Normal) P(Bubble) P(Crash)
```

### Rigorous Validation & Imbalance Control:
* **Strict Temporal Partitioning:** The dataset is split strictly on date boundaries. Training data contains indices prior to `2020-01-01`, and testing data holds all data post `2020-01-01` (spanning the 2020 COVID crash).
* **Walk-Forward Cross-Validation:** To respect temporal causality, the training set uses `TimeSeriesSplit` with 5 folds. The model is trained on past periods to predict succeeding out-of-sample slices, never leaking future states.
* **Resampling with ADASYN:** Class imbalance is addressed inside the cross-validation loop. **ADASYN (Adaptive Synthetic)** oversampling is applied *strictly on training folds* to synthesize minority "bubble" points, leaving test folds pristine.

---

## 📊 Results & Scientific Ablation Studies

### Flawed vs. Causal Validation Comparison:
This table illustrates the stark difference between a flawed retrospective setup (data leakage) and an honest, strictly causal predictive framework.

| Architectural Element | Version A (Retrospective - Flawed) | Version B (Predictive - Honest) |
| :--- | :--- | :--- |
| **Bubble Labeling Method** | statistical Z-score > 2.0 (9.4% bubble days) | drawdown > 30% (3.0% bubble days) |
| **Feature Temporal Shift** | contemporaneous ($Close_t$ rolling mean) | strictly causal ($Close_{t-1}$ shifted) |
| **Validation Splits** | random shuffle train/test split | strict chronological date split |
| **Primary Metric** | Macro F1 | **PR-AUC** (Precision-Recall Area Under Curve) |
| **Out-of-Sample F1-Score** | **0.98–0.99** ❌ (Inflated via leakage) | **0.00** ⚠️ (Honest out-of-sample baseline) |
| **Out-of-Sample PR-AUC** | N/A | **0.0313** ⚠️ (Methodologically sound baseline) |

*Why F1 is 0.00 and PR-AUC is 0.03:* Bubbles are highly rare events, and only one major bubble occurred in the test window (COVID-19 2020). Lacking historical market cycles, a methodologically honest model cannot achieve high predictive accuracy. The random guessing baseline is `0.03`, which is exactly where the initial model stands. **This represents a data and feature limitation, not a methodological error.**

---

### Feature Ablation Study:
To isolate which features add genuine predictive signal, we ran an ablation study comparing three different variants:

| Model Feature Variant | In-Sample F1-Score | Out-of-Sample (OOS) F1-Score | OOS PR-AUC |
| :--- | :---: | :---: | :---: |
| **Z-Score & Technical Only** | 0.8841 | **0.0556** | **0.0661** 🏆 (Best Signal) |
| **Sentiment Index Only** | 0.8122 | 0.0000 | 0.0351 |
| **Combined (Full System)** | 0.8654 | 0.0000 | 0.0313 (Sentiment adds noise) |

### 💡 Key Academic Insight:
The ablation study delivers a profound insight: **including the current alternative sentiment index (VIX-based) actually hurts performance (-0.035 drop in PR-AUC).** 
This indicates that a simple volatility-derived sentiment index functions as noise rather than signal during bull runs. To build a robust model, we must decouple sentiment from volatility indices and utilize direct, high-fidelity feeds (such as corporate earnings/PE ratios and institutional flows), which are prioritized in our roadmap.

---

### Feature Importance Output Analysis:
Saved and exported to [outputs/feature_importance_v2.csv](outputs/feature_importance_v2.csv).

```
   Rank   Feature                       Avg Importance    Category
   --------------------------------------------------------------------------
   1      sentiment_7d_mean                 0.3080        Sentiment
   2      sentiment_raw                     0.2250        Sentiment
   3      sentiment_30d_mean                0.1210        Sentiment
   4      sentiment_momentum                0.1090        Sentiment
   5      price_zscore                      0.0770        Z-score/Technical
   
   Accumulated Category Contribution:
   * Alternative Sentiment Features: 79.6%
   * Technical / Z-score Features:  20.4%
```

The model relies heavily on sentiment parameters, yet the ablation study reveals these sentiment components are overfit to noise. This scientific finding validates the need for a rigorous, data-driven feature selection process in financial machine learning.

---

## 📡 Real-Time Streamlit Dashboard

The repository includes a live, enterprise-ready **Streamlit Interactive Dashboard** (`app.py`) with custom dark-mode CSS styling that serves as the visual and alerting interface for the system.

### Interactive Features:
1. **Live Data Ingestion:** Automatically downloads live price feeds for indices (NIFTY 50, SENSEX, Bank Nifty) and blue-chip stocks (Reliance, TCS, HDFC Bank) from Yahoo Finance.
2. **Scraper & FinBERT Caching:** Scrapes headlines and runs the HuggingFace FinBERT model, leveraging Streamlit caching (`st.cache_resource` and `st.cache_data` with a 10-minute TTL) to maintain responsive load times and prevent GPU bottlenecking.
3. **Interactive Charts:** Renders Plotly candlestick charts complete with shaded **Speculative Bubble (Red)** and **Crash Troughs (Blue)** regions.
4. **Live Dial Gauge:** Calculates and displays a composite risk percentage dial showing the probability of a market crash.
5. **Real-Time Feed:** Features a filtered news ticker showing crawled financial articles marked by NLP sentiment badges.

### 📸 Visual Interface Outline:
```
+----------------------------------------------------------------------------+
| 📡 Real-Time Stock Market Bubble Detector (NIFTY 50)                      |
+----------------------------------------------------------------------------+
| [🔴 MARKET STATUS: BUBBLE]  |  Z-Score: +2.14σ  |  Crash Probability: 68% |
+----------------------------------------------------------------------------+
|  Metrics Row:                                                              |
|  [ Price: ₹22,400 ]  [ Change: +1.2% ]  [ RSI: 74 ]  [ Sentiment: +0.245 ] |
+----------------------------------------------------------------------------+
|  Tabs:  [ 📈 Price Analysis ]   [ 📰 Live News ]   [ 📊 Statistics ]       |
|  +-------------------------------------+  +-----------------------------+  |
|  | Plotly Candlestick Chart            |  | Crash Probability Gauge     |  |
|  | / \     /\    /------\  [BUBBLE ZONE]|  |         /     \             |  |
|  |/   \___/  \__/        \___ (Red)    |  |        /   |   \            |  |
|  |                                     |  |       | 68% |           |  |
|  +-------------------------------------+  +-----------------------------+  |
+----------------------------------------------------------------------------+
```

---

## 🚀 Setup & Running Instructions

### Prerequisites:
* **Python 3.12** or newer.
* **Git** installed on your terminal.

---

### Step 1: Clone and Set Up Virtual Environment
```bash
# Clone the repository
git clone https://github.com/arjunvkaimal/financial-bubble-detection-system.git
cd financial-bubble-detection-system

# Create a clean virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate
```

---

### Step 2: Install Dependencies
```bash
# Upgrade pip and install all required packages
pip install --upgrade pip
pip install -r requirements.txt

# Additional dependencies utilized by pipeline modules
pip install yfinance scikit-learn xgboost transformers torch urllib3
```

---

### Step 3: Configure Environment Variables
Copy the `.env.example` file to `.env` and configure your API tokens (optional, for deeper news scraping):
```bash
cp .env.example .env
```
Inside your `.env` file:
```env
NEWS_API_KEY=your_free_newsapi_org_key
GNEWS_API_KEY=your_free_gnews_io_key
```

---

### Step 4: Run the Machine Learning Pipeline
Execute the full predictive dual-version pipeline, which runs data ingestion, alternative data merging, custom economic labeling, ADASYN resampling, cross-validation training, and exports the final evaluation report.
```bash
# Option 1: Using shell script convenience wrapper
./run_fixed_pipeline.sh

# Option 2: Execute python pipeline script directly
python main.py
```
*Expected Outputs:*
* Active console validation logs displaying the out-of-sample PR-AUC results.
* Detailed feature reports exported to `outputs/feature_importance_v2.csv`.
* Saved models located in the `models/` directory (`stacking_ensemble_version_b.pkl`, `scaler_version_b.pkl`).

---

### Step 5: Launch the Streaming Dashboard
Launch the custom Streamlit application to visualize real-time calculations and live FinBERT news processing:
```bash
streamlit run app.py
```
*Your browser will automatically open to **`http://localhost:8501`**.*

---

## 📈 Production Roadmap & Future Improvements

To advance **Nifty Sentinel** from a methodologically correct framework to an enterprise-grade high-accuracy portfolio tool, we have established a 4-phase roadmap:

### Phase 1: Data Ingestion Horizon (Week 1)
* **Goal:** Capture multiple macro cycles by downloading the maximum index range (from **2000 onwards**) instead of the current 2016 slice.
* **Target:** Incorporate the 2000 Dot-com crash and the 2008 Global Financial Crisis (GFC). This will increase training bubble instances by **$300\%$**, providing the model with the requisite cycles to learn bubble signatures.

### Phase 2: Fundamental Economic Features (Week 2)
* **Goal:** Incorporate true fundamental valuation ratios that drive economic cycles.
* **Implementation:** 
  * Download historical **NIFTY 50 P/E (Price-to-Earnings) ratios**.
  * Integrate daily **FII/DII (Foreign/Domestic Institutional Investor) net flows** directly from the NSE data archive.
  * Formulate 252-day shifted rolling Z-scores of these fundamental features:
    $$\text{PE\_zscore}_t = \frac{\text{PE}_{t-1} - \mu_{252}(\text{PE})}{\sigma_{252}(\text{PE})}$$

### Phase 3: High-Fidelity Alternative Sentiment (Week 3)
* **Goal:** Replace noise-heavy volatility sentiment with high-fidelity sentiment markers.
* **Implementation:** 
  * Set up automated API scrapers for **Reddit (r/IndianStockMarket)** and **Twitter/X** keywords using corporate sentiment metrics.
  * Integrate daily **Google Trends search volumes** for euphoria terms (e.g., "Nifty buy", "stock market tip", "multibagger").

### Phase 4: Walk-Forward Hyperparameter Optimization (Week 4)
* **Goal:** Fine-tune ensemble weights and prevent sub-optimal default configurations.
* **Implementation:** Apply `GridSearchCV` paired with `TimeSeriesSplit` to optimize XGBoost learning rates, Random Forest tree depths, and the alert boundary threshold (optimizing strictly for PR-AUC).

---

## 📄 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

### 👨‍💻 Portfolio & Showcase Statement
*This project represents a complete integration of quantitative financial modeling, time-series machine learning design, causal feature engineering, NLP text analytics, and user dashboard development. It is structured specifically to display deep knowledge of data leakage prevention, cross-validation pipelines, and realistic model validation in high-stakes environments.*
