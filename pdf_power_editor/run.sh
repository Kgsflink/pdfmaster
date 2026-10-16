#!/usr/bin/env bash
# PDF Power Editor — launcher (Linux / macOS / Android-Termux)
cd "$(dirname "$0")" || exit 1
export PPE_DATA="${PPE_DATA:-$(pwd)}"
export PORT="${PORT:-8000}"
echo "Starting PDF Power Editor on http://localhost:${PORT}"
exec python3 app.py
