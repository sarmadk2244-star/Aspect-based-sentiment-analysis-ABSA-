# Deploy ABSA Studio to a Permanent Live URL (24/7 Online)

Running `localhost:8501` only works while your computer is turned on. To make **ABSA Studio**
work **any time, from any phone or computer, on a clean HTTPS URL**, deploy it once using any
of the free options below. All required config files are already included in this folder.

---

## Option 1: Streamlit Community Cloud (Recommended — Easiest & Free)
Gives you a permanent HTTPS URL such as `https://absa-studio.streamlit.app`.

1. Create a free account at https://github.com and create a **new repository** (e.g. `absa-studio`).
2. Upload the contents of the **`ABSA_Project`** folder to the root of that repository so `app.py`, `requirements.txt`, `src/`, `data/`, and `.streamlit/` sit at the top level.
   > Do **not** upload the `venv/` folder (`.gitignore` already excludes it if using Git).
3. Visit https://share.streamlit.io and sign in with GitHub.
4. Click **New app** and enter:
   - **Repository:** `<your-username>/absa-studio`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (optional):** pick a clean custom subdomain like `absa-studio`
   - **Advanced settings → Python version:** `3.12`
5. Click **Deploy!** — in 1–2 minutes your live HTTPS website is online permanently.

> Every time you push an update to GitHub, Streamlit Community Cloud automatically checks and updates your live site.

---

## Option 2: Render (Free Cloud Web Service — Ready Blueprint)
Gives you a permanent HTTPS URL such as `https://absa-studio.onrender.com` and supports custom domains.

1. Push the contents of `ABSA_Project` to a GitHub repository.
2. Sign in at https://render.com with GitHub.
3. Click **New + → Blueprint** and select your repository.
4. Render automatically reads **`render.yaml`**, builds with Python 3.12, runs the `/_stcore/health` check, and launches your site on HTTPS.

> Note: Render's free tier may spin down after 15 minutes of inactivity and wake automatically (~30s) when someone visits. Upgrade to a paid plan for instant always-warm responses and a custom domain.

---

## Option 3: Docker (Any Cloud / VPS / Railway / Cloud Run / Hugging Face Spaces)
This project ships with a secure, non-root **`Dockerfile`** with built-in health checking.

Build and run locally or on any container host:
```bash
docker build -t absa-studio .
docker run -p 8501:8501 absa-studio
```

Then open `http://localhost:8501` (or your cloud host's HTTPS URL). On Railway, Fly.io, or Google Cloud Run, the container automatically binds to the platform's `$PORT` environment variable.

---

## Using Your Own Custom Domain (e.g. `https://absa.yourdomain.com`)
- On **Render / Railway / Cloud Run**: open **Settings → Custom Domains**, add your domain, and copy the provided CNAME record into your domain registrar's DNS settings. HTTPS SSL certificates are provisioned automatically.

---

## Pre-Deployment Checklist (Already Verified)
- `requirements.txt` uses clean, cross-platform, major-version-pinned dependencies (no Windows-only packages)
- No hardcoded local file paths (`C:\...`, `localhost`, or `127.0.0.1`) inside `app.py` or `src/absa_engine.py`
- `.streamlit/config.toml` configured with `headless = true`, `enableCORS = true`, `enableXsrfProtection = true`
- `.gitignore` and `.dockerignore` exclude `venv/`, `__pycache__/`, `.pytest_cache/`, and secrets
- `.github/workflows/ci.yml` automatically checks syntax, runs `pytest`, and verifies `/_stcore/health` on every push
