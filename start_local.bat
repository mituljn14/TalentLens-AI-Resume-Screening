@echo off
start "Ollama" cmd /k "ollama serve"
timeout /t 3 >nul
start "FastAPI" cmd /k "python backend\main.py"
timeout /t 3 >nul
start "Streamlit" cmd /k "streamlit run frontend\app.py"
echo.
echo Local Resume Screening started.
echo FastAPI: http://localhost:8000/docs
echo Streamlit: http://localhost:8501
