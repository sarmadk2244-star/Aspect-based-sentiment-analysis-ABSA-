@echo off
title ABSA Studio - Aspect-Based Sentiment Analysis
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup instructions from README.md.
    pause
    exit /b 1
)

echo Starting ABSA Studio web application...
echo Your browser will open at http://localhost:8501
echo Press Ctrl+C in this window to stop the server.
echo.
"venv\Scripts\python.exe" -m streamlit run app.py
pause
