@echo off
REM SymptomSage — Start Script (Windows CMD / PowerShell)
REM Usage:
REM   start.bat              -> launches Streamlit web UI
REM   start.bat --index-only -> index corpus only, no UI
REM   start.bat --cli "your query" -> single CLI query

setlocal EnableDelayedExpansion

SET SOLUTION_DIR=%~dp0
SET GATEWAY_DIR=D:\EAG\EAG\Class 23 May\LLMGateway\llm_gatewayV7
SET LOGS_DIR=%SOLUTION_DIR%logs
SET STATE_DIR=%SOLUTION_DIR%state

REM ── Parse args ─────────────────────────────────────────────────────────────
SET CLI_QUERY=
SET INDEX_ONLY=false
:parse_args
IF "%~1"=="--cli" (
    SET CLI_QUERY=%~2
    SHIFT & SHIFT
    GOTO parse_args
)
IF "%~1"=="--index-only" (
    SET INDEX_ONLY=true
    SHIFT
    GOTO parse_args
)

REM ── Banner ─────────────────────────────────────────────────────────────────
echo.
echo   ============================================
echo     SymptomSage  v0.1.0  [Windows]
echo     Medical Symptoms Knowledge Base  (RAG)
echo   ============================================
echo.

REM ── Check .env ────────────────────────────────────────────────────────────
IF NOT EXIST "%SOLUTION_DIR%.env" (
    echo [ERROR] .env not found.
    echo         Copy .env.example to .env and fill in your Gemini API keys.
    exit /b 1
)
echo [OK] .env found

REM ── Ensure dirs ───────────────────────────────────────────────────────────
IF NOT EXIST "%LOGS_DIR%" mkdir "%LOGS_DIR%"
IF NOT EXIST "%STATE_DIR%" mkdir "%STATE_DIR%"

REM ── Check if gateway already running ──────────────────────────────────────
curl -s http://localhost:8107/health >nul 2>&1
IF %ERRORLEVEL% EQU 0 (
    echo [OK] LLMGatewayV7 already running on port 8107
    GOTO check_index
)

REM ── Start gateway ─────────────────────────────────────────────────────────
IF NOT EXIST "%GATEWAY_DIR%" (
    echo [ERROR] Gateway directory not found: %GATEWAY_DIR%
    echo         Update GATEWAY_DIR in this script to match your setup.
    exit /b 1
)

echo [INFO] Starting LLMGatewayV7 in background...
pushd "%GATEWAY_DIR%"
start "LLMGatewayV7" /min cmd /c "uv run main.py >> "%LOGS_DIR%\gateway.log" 2>&1"
popd

echo [INFO] Waiting for gateway on http://localhost:8107 (up to 45s)...
SET /a WAIT_COUNT=0
:wait_gateway
SET /a WAIT_COUNT+=1
IF %WAIT_COUNT% GTR 45 (
    echo [ERROR] Gateway did not start within 45 seconds. Check logs\gateway.log
    exit /b 1
)
curl -s http://localhost:8107/health >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    timeout /t 1 /nobreak >nul
    GOTO wait_gateway
)
echo [OK] Gateway ready after %WAIT_COUNT%s

REM ── Index corpus ──────────────────────────────────────────────────────────
:check_index
IF NOT EXIST "%STATE_DIR%\index.faiss" (
    echo [INFO] No FAISS index found — indexing corpus (first run, ~5-10 min)...
    cd /d "%SOLUTION_DIR%"
    uv run python index_corpus.py
    IF %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Corpus indexing failed.
        exit /b 1
    )
    echo [OK] Corpus indexed successfully
) ELSE (
    echo [OK] FAISS index found — skipping re-index
)

IF "%INDEX_ONLY%"=="true" (
    echo [DONE] Index-only mode complete. Remove --index-only to start the UI.
    exit /b 0
)

REM ── Launch ─────────────────────────────────────────────────────────────────
cd /d "%SOLUTION_DIR%"

IF NOT "%CLI_QUERY%"=="" (
    echo [INFO] Running CLI query: %CLI_QUERY%
    echo.
    uv run python agent7.py "%CLI_QUERY%"
) ELSE (
    echo [INFO] Starting Streamlit UI at http://localhost:8501 ...
    echo.
    echo   Open your browser: http://localhost:8501
    echo   Close this window or press Ctrl+C to stop.
    echo.
    uv run streamlit run app.py --server.port 8501
)

endlocal
