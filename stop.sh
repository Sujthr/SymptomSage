#!/usr/bin/env bash
# SymptomSage — Stop Script (Git Bash / Linux / macOS)

SOLUTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS_DIR="$SOLUTION_DIR/logs"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
log()  { echo -e "${GREEN}[$(date '+%H:%M:%S')]${NC} $*"; }
warn() { echo -e "${YELLOW}[$(date '+%H:%M:%S')]${NC} $*"; }

echo -e "${RED}Stopping SymptomSage services...${NC}"

# ── Stop Streamlit ─────────────────────────────────────────────────────────
if [ -f "$LOGS_DIR/streamlit.pid" ]; then
  PID=$(cat "$LOGS_DIR/streamlit.pid")
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID" && log "Streamlit stopped (PID $PID)"
  else
    warn "Streamlit PID $PID not running"
  fi
  rm -f "$LOGS_DIR/streamlit.pid"
else
  # Fallback: kill by pattern
  pkill -f "streamlit run app.py" 2>/dev/null && log "Streamlit stopped (by name)" || warn "Streamlit not running"
fi

# ── Stop Gateway ──────────────────────────────────────────────────────────────
if [ -f "$LOGS_DIR/gateway.pid" ]; then
  PID=$(cat "$LOGS_DIR/gateway.pid")
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID" && log "LLMGatewayV7 stopped (PID $PID)"
  else
    warn "Gateway PID $PID not running"
  fi
  rm -f "$LOGS_DIR/gateway.pid"
else
  # Fallback: kill by port
  GPID=$(lsof -ti:8107 2>/dev/null)
  if [ -n "$GPID" ]; then
    kill "$GPID" && log "LLMGatewayV7 stopped (port 8107, PID $GPID)"
  else
    warn "LLMGatewayV7 not running on port 8107"
  fi
fi

log "All SymptomSage services stopped."
