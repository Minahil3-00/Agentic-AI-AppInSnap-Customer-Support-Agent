import os
import sys
import time
import threading
import webbrowser

import uvicorn

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
AGENTS_DIR = os.path.join(PROJECT_ROOT, "Agents")
INGESTION_DIR = os.path.join(PROJECT_ROOT, "Ingestion")
BACKEND_DIR = os.path.join(PROJECT_ROOT, "Backend")
FRONTEND_FILE = os.path.join(PROJECT_ROOT, "Frontend", "index.html")

for path in (AGENTS_DIR, INGESTION_DIR, BACKEND_DIR):
    if path not in sys.path:
        sys.path.append(path)

# Import the FastAPI app object directly from Backend/App.py
from App import app  # noqa: E402

HOST = "127.0.0.1"
PORT = 8000


def open_frontend_when_ready():
    """Wait a moment for the server to come up, then open the chat widget."""
    time.sleep(2)
    if os.path.exists(FRONTEND_FILE):
        webbrowser.open(f"file://{FRONTEND_FILE}")
        print(f"Opened frontend: {FRONTEND_FILE}")
    else:
        print(f"[WARN] Frontend file not found at {FRONTEND_FILE} -- open it manually.")


def main():
    threading.Thread(target=open_frontend_when_ready, daemon=True).start()

    print(f"Starting backend at http://{HOST}:{PORT} ...")
    uvicorn.run(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()