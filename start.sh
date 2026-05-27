#!/usr/bin/env bash
# SymptomSage — Start Script (Git Bash / Linux / macOS)
# Usage: bash start.sh [--cli "your query here"] [--index-only]

set -e

SOLUTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GATEWAY_DIR="D:/EAG/EAG/Class 23 May/LLMGateway/llm_gatewayV7"
LOGS_DIR="$SOLUTION_DIR/logs"
STATE_DIR="$SOLUTION_DIR/state"

# ── Colours ──────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
CYAN='\033[0;36m'; BOLD='\033[1m'; NC='\033[0m'

banner() {
  echo -e "${CYAN}${BOLD}"
  echo "  ╔══════════════════════════════════════════════╗"
  echo "  ║          SymptomSage  ⚕  v0.1.0             ║"
  echo "  ║   Medical Symptoms Knowledge Base (RAG)      ║"
  echo "  ╚══════════════════════════════════════════════╝"
  echo -e "${NC}"
}

log()  { echo -e "${GREEN}[$(date '+%H:%M:%S')]${NC} $*"; }
warn() { echo -e "${YELLOW}[$(date '+%H:%M:%S')] WARN:${NC} $*"; }
err()  { echo -e "${RED}[$(date '+%H:%M:%S')] ERROR:${NC} $*" >&2; }

# ── Parse args ───────────────────────────────────────────────────────────────
CLI_QUERY=""
INDEX_ONLY=false
while [[ $# -gt 0 ]]; do
  case $1 in
    --cli)      CLI_QUERY="$2"; shift 2 ;;
    --index-only) INDEX_ONLY=true; shift ;;
    *) err "Unknown argument: $1"; exit 1 ;;
  esac
done

banner

# ── Check .env ───────────────────────────────────────────────────────────────
if [ ! -f "$SOLUTION_DIR/.env" ]; then
  err ".env not found."
  echo "  Run: cp .env.example .env  then add your Gemini API keys."
  exit 1
fi
log ".env found"

# ── Ensure logs dir exists ───────────────────────────────────────────────────
mkdir -p "$LOGS_DIR" "$STATE_DIR"

# ── Check if gateway is already running ──────────────────────────────────────
GATEWAY_RUNNING=false
if curl -s http://localhost:8107/health > /dev/null 2>&1; then
  log "LLMGatewayV7 already running on port 8107"
  GATEWAY_RUNNING=true
fi

# ── Start gateway ─────────────────────────────────────────────────────────────
if [ "$GATEWAY_RUNNING" = false ]; then
  log "Starting LLMGatewayV7..."
  if [ ! -d "$GATEWAY_DIR" ]; then
    err "Gateway directory not found: $GATEWAY_DIR"
    err "Update GATEWAY_DIR in this script to match your LLMGatewayV7 location."
    exit 1
  fi

  (cd "$GATEWAY_DIR" && uv run main.py >> "$LOGS_DIR/gateway.log" 2>&1) &
  GATEWAY_PID=$!
  echo "$GATEWAY_PID" > "$LOGS_DIR/gateway.pid"
  log "Gateway started (PID $GATEWAY_PID) — log: logs/gateway.log"

  # Wait for gateway to be ready (up to 45 seconds)
  log "Waiting for gateway on http://localhost:8107 ..."
  for i in $(seq 1 45); do
    if curl -s http://localhost:8107/health > /dev/null 2>&1; then
      log "Gateway ready after ${i}s"
      break
    fi
    if [ "$i" -eq 45 ]; then
      err "Gateway did not respond within 45s. Check logs/gateway.log"
      exit 1
    fi
    sleep 1
  done
fi

# ── Index corpus (first run) ──────────────────────────────────────────────────
if [ ! -f "$STATE_DIR/index.faiss" ]; then
  log "No FAISS index found — indexing corpus (this takes ~5-10 min first time)..."
  cd "$SOLUTION_DIR"
  uv run python index_corpus.py
  log "Corpus indexed successfully"
else
  log "FAISS index found — skipping re-index (delete state/ to force re-index)"
fi

if [ "$INDEX_ONLY" = true ]; then
  log "Done (--index-only mode). Run without --index-only to start the UI."
  exit 0
fi

# ── Launch ────────────────────────────────────────────────────────────────────
cd "$SOLUTION_DIR"

if [ -n "$CLI_QUERY" ]; then
  # CLI mode — single query with Rich terminal UI
  log "Running CLI query: \"$CLI_QUERY\""
  echo ""
  uv run python agent7.py "$CLI_QUERY"
else
  # Default: Streamlit web UI
  log "Starting Streamlit UI at http://localhost:8501 ..."
  echo ""
  echo -e "  ${CYAN}Open your browser: http://localhost:8501${NC}"
  echo -e "  ${YELLOW}Press Ctrl+C to stop${NC}"
  echo ""
  uv run streamlit run app.py --server.port 8501 2>&1 | tee "$LOGS_DIR/streamlit.log" &
  STREAMLIT_PID=$!
  echo "$STREAMLIT_PID" > "$LOGS_DIR/streamlit.pid"
  wait "$STREAMLIT_PID"
fi
