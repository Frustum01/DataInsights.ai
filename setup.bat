@echo off
echo ========================================================
echo DataInsights.ai - Full Project Setup
echo ========================================================
echo.

echo [1/3] Installing Node.js dependencies for all workspaces...
call npm run install:all
if %errorlevel% neq 0 (
    echo Error installing Node dependencies.
    exit /b %errorlevel%
)

echo.
echo [2/3] Setting up Python virtual environment...
if not exist ".venv" (
    python -m venv .venv
    echo Virtual environment created.
) else (
    echo Virtual environment already exists.
)

echo.
echo [3/3] Installing Python dependencies...
call .venv\Scripts\activate.bat
echo Installing ml_engine requirements...
pip install -r ml_engine\requirements.txt
echo Installing offline-chatbot requirements...
pip install -r offline-chatbot\requirements.txt

echo.
echo ========================================================
echo Setup Complete!
echo ========================================================
echo.
echo To start the entire project (Node Backend, React Frontend, and Python API), run:
echo npm run dev
echo.
pause
