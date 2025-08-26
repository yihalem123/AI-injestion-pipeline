@echo off
echo Starting Time Series AI Agent...
echo.

REM Check if virtual environment exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Install requirements if needed
echo Installing requirements...
pip install -r requirements.txt

REM Check if OPENAI_API_KEY is set
if "%OPENAI_API_KEY%"=="" (
    echo.
    echo WARNING: OPENAI_API_KEY environment variable is not set!
    echo Please set your OpenAI API key before running the application.
    echo You can set it with: set OPENAI_API_KEY=your_api_key_here
    echo.
    pause
    exit /b 1
)

echo.
echo Starting the application...
echo The app will be available at: http://localhost:8000
echo Press Ctrl+C to stop the server
echo.

REM Start the application
python main.py

pause

