#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export TF_CPP_MIN_LOG_LEVEL=2
export ASISTENTE_API_URL="http://127.0.0.1:${API_PORT:-8000}"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
[[ -f modelos/evidencia.keras ]] || { echo "Falta modelos/evidencia.keras; revisa README.md" >&2; exit 1; }
command -v waitress-serve >/dev/null
command -v streamlit >/dev/null
waitress-serve --listen="127.0.0.1:${API_PORT:-8000}" --threads=2 wsgi:app &
api=$!
trap 'kill "$api" 2>/dev/null || true' EXIT
python - <<'PY'
import os,time,requests
for _ in range(100):
    try:
        a=requests.get(os.environ["ASISTENTE_API_URL"]+"/health",timeout=1)
        if a.ok and a.json().get("vision"):
            break
    except (requests.RequestException,ValueError):
        pass
    time.sleep(.3)
else:
    raise SystemExit("La API no reportó texto y visión listos; revisa el registro de arranque.")
PY
streamlit run app.py --server.address 127.0.0.1 --server.port "${UI_PORT:-8501}"
