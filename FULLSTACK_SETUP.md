# Ampera Full-Stack Upgrade — Setup & Free Deployment Guide

This archive upgrades **Ampera** to a 3-tier **FastAPI + HTML5 / CSS3 / JavaScript + Plotly.js** web app while keeping your existing `src/` ML pipeline, trained `models/theft_model.joblib`, and Streamlit `app.py` backup untouched.

## 1. Extract into your project folder
Copy all extracted contents directly into:
```text
C:\Users\amolc\Desktop\ETD 2\electricity-theft-detection\
```
Make sure `api.py`, `frontend/`, `Dockerfile`, `.dockerignore`, `render.yaml`, `requirements-web.txt`, and `tests/test_api.py` sit inside that root folder.

## 2. Install web dependencies & run locally
With `(.venv)` active in PowerShell:
```powershell
pip install -r requirements-web.txt
python -m unittest discover -s tests -v
uvicorn api:app --reload --port 8000
```
- **Dashboard:** http://127.0.0.1:8000
- **Interactive Swagger API Docs (great for viva!):** http://127.0.0.1:8000/docs

## 3. Update `.gitignore` before pushing to GitHub
Add this line to `.gitignore` so your local SQLite inspection log is not committed:
```gitignore
ampera_cases.db
```

## 4. Deploy for Free on Render (no credit card required)
Note: Hugging Face Spaces changed its free tier in mid-2026 so new CPU Docker/Gradio Spaces require a paid PRO plan ($9/month). **Render's Free Web Service** remains free with no credit card:
- 512 MB RAM, 0.1 CPU, 750 free instance-hours/month
- Spins down after 15 minutes idle (~1 minute wake-up)
- Ephemeral local filesystem (SQLite case notes persist permanently on your laptop, but reset on cloud sleep/redeploy)

Steps:
1. Push your updated repo (including `api.py`, `frontend/`, `requirements-web.txt`, `render.yaml`, `models/theft_model.joblib`, `data/processed/demo_sample.csv`, and `data/processed/model_comparison.csv`) to GitHub.
2. Sign in to https://render.com with GitHub (no card required).
3. Click **New → Blueprint** (reads `render.yaml`) **or** **New → Web Service**, select your repo, and choose the **Free** plan:
   - **Build Command:** `pip install -r requirements.txt -r requirements-web.txt`
   - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/health`
4. Click **Create Web Service**. Your live URL will be ready after the first build completes.

## 5. Optional Docker run (local or any container host)
```powershell
docker build -t ampera .
docker run -p 8000:8000 ampera
```
