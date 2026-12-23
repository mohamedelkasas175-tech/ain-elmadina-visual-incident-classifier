@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost
if errorlevel 1 goto failed
exit /b 0

:failed
echo Could not start AIN. Check Python 3.12 and review the error above.
pause
exit /b 1
