# Gaming Perception & Semantic Analysis Dashboard

## 1. Project Overview

The **Gaming Perception & Semantic Analysis Dashboard** is a high-performance Data Mining and AI-driven ecosystem. Designed to quantify subjective community sentiment, the system maps how players perceive character balance, toxicity, and "quality of life" across four distinct gaming universes: **League of Legends, Valorant, Dead by Daylight, and Mortal Kombat**.

This project provides a comprehensive analytical pipeline that transforms raw, unstructured community forum text into actionable statistical insights, facilitating cross-universe comparisons through advanced NLP and Machine Learning techniques.

## 2. Mathematical & Analytical Methodology

The system employs a multi-layered analytical framework:

- **Custom Lexicon Scoring:** Utilizes domain-specific Regex-based parsers to extract sentiment metrics (Rage, Joy, Despair) and balance demands (Nerf/Buff) with strict word-boundary constraints, ensuring high precision in slang-heavy gaming contexts.
- **TF-IDF Vectorization:** Constructs high-dimensional vector spaces for 269 unique characters. By penalizing common terminology and rewarding unique "semantic anchors" (e.g., specific move names), the system enables accurate mathematical mapping of character perception.
- **Cosine Similarity Engines:** Measures the angular distance between character vectors, allowing the dashboard to identify "Multiverse Anomalies"—where different characters in different games trigger nearly identical community discourse.
- **Composite Feature Engineering:** Implements weighted Stress Indices by aggregating toxicity and rage metrics, enabling genre-level comparisons between competitive Esports and psychological Horror titles.

## 3. System Architecture

- **`Data_Pipeline.py`**: The orchestration engine. It manages the synthetic data generation and ETL processes, ensuring a clean, 2,067-row context-aware dataset is available for analysis.
- **`Main_Analysis.ipynb`**: The analytical core. This notebook documents the cleaning workflow, statistical normalization, and the training of the Logistic Regression model for source-game classification.
- **`app.py`**: The Streamlit frontend. An optimized dashboard featuring marginal distribution plots, dynamic scatter matrices, and radar charts for multi-dimensional character comparison.
- **AI Oracle (Data-Grounded Prompting)**: Integrates `gemini-2.5-flash` via the Google Generative AI SDK. The model operates under a "data-grounded" constraint, utilizing the processed CSV as its primary context to prevent AI hallucination and ensure factual reporting based on the project's own data metrics.

## 4. Technical Requirements & Installation

To maintain environment consistency, this project uses Conda/VirtualEnv.

### Prerequisites

- Python 3.10+
- Conda or Pip

### Quick-Start Guide

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/gaming-perception-analyzer.git](https://github.com/your-username/gaming-perception-analyzer.git)
    cd gaming-perception-analyzer
    ```
2.  **Environment Setup:**
    Execute the master setup file to build the dependencies:
    ```bash
    setup.bat
    ```
3.  **Run the Dashboard:**
    Trigger the execution script to rebuild the data pipeline and launch the interface:
    ```bash
    run_project.bat
    ```

## 5. Security & Performance

- **Security:** API keys and environment variables are strictly managed via `.env` files, which are excluded from version control to prevent credential exposure.
- **Performance:** The platform features a **Local Fallback Engine**. In the event of network latency or API rate-limiting (429 errors), the system automatically routes queries to a local NLP parser to ensure uninterrupted operation.

## 6. Project Credentials

- **Author**: Davide Luca-Sfia
- **Course**: Data Mining (3rd Year, CTI English)
- **Institution**: Politehnica University of Timișoara (UPT)
