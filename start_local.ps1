Start-Process powershell -ArgumentList '-NoExit','-Command','ollama serve'
Start-Sleep 3
Start-Process powershell -ArgumentList '-NoExit','-Command','python backend/main.py'
Start-Sleep 3
Start-Process powershell -ArgumentList '-NoExit','-Command','streamlit run frontend/app.py'
