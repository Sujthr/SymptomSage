@echo off
REM SymptomSage — Stop Script (Windows CMD)
REM Kills the Streamlit UI (port 8501) and LLMGatewayV7 (port 8107)

echo.
echo   Stopping SymptomSage services...
echo.

REM ── Stop Streamlit (port 8501) ─────────────────────────────────────────────
SET STREAMLIT_PID=
FOR /f "tokens=5" %%a IN ('netstat -aon ^| findstr ":8501 " ^| findstr "LISTENING"') DO (
    SET STREAMLIT_PID=%%a
)
IF NOT "%STREAMLIT_PID%"=="" (
    taskkill /PID %STREAMLIT_PID% /F >nul 2>&1
    echo [OK] Streamlit stopped (PID %STREAMLIT_PID%)
) ELSE (
    echo [SKIP] Streamlit not found on port 8501
)

REM ── Stop Gateway (port 8107) ───────────────────────────────────────────────
SET GATEWAY_PID=
FOR /f "tokens=5" %%a IN ('netstat -aon ^| findstr ":8107 " ^| findstr "LISTENING"') DO (
    SET GATEWAY_PID=%%a
)
IF NOT "%GATEWAY_PID%"=="" (
    taskkill /PID %GATEWAY_PID% /F >nul 2>&1
    echo [OK] LLMGatewayV7 stopped (PID %GATEWAY_PID%)
) ELSE (
    echo [SKIP] LLMGatewayV7 not found on port 8107
)

REM ── Cleanup PID files ─────────────────────────────────────────────────────
IF EXIST "logs\gateway.pid" del /q "logs\gateway.pid"
IF EXIST "logs\streamlit.pid" del /q "logs\streamlit.pid"

echo.
echo   All SymptomSage services stopped.
echo.
