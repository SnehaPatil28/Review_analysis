# PayEase UPI Review Intelligence

A Streamlit dashboard for analyzing PayEase UPI app reviews, tracking issues, and exploring review trends.

## Tech stack

- **Python** — application runtime
- **Streamlit** — interactive dashboard UI
- **Pandas** — review data processing
- **Plotly** — interactive charts
- **SQLite** — local review and issue-registry storage
- **scikit-learn** — TF-IDF and LinearSVC issue classification
- **VADER Sentiment** — review sentiment analysis
- **Joblib** — loading the saved classification model

## Requirements

- Python 3.10 or later
- pip

## Setup and run (Windows PowerShell)

Run these commands from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

If PowerShell prevents environment activation, either allow it for the current terminal with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, or skip activation and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Project files

- `app.py` — Streamlit dashboard and review workflows
- `db.py` — SQLite setup and review/issue persistence
- `processing.py` — input validation, sentiment, and theme classification
- `scoring.py` — issue priority scoring
- `insights.py` — data-driven review insights
- `requirements.txt` — Python package dependencies
- `.streamlit/config.toml` — default light theme
- `data/payease_upi_reviews_600.csv` — included review data used to seed the database
- `data/payease.db` — local SQLite database
- `Model/review_theme_model.pkl` — saved review-theme classification model

The app initializes its database on first run. Keep the included CSV and model files in their project folders.
