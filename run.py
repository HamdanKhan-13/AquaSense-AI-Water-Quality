from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "backend" / "models" / "aquasense_model_bundle.joblib"
HOST = "127.0.0.1"
PORT = 8000
URL = f"http://{HOST}:{PORT}"


def _open_browser_when_ready() -> None:
    """Poll /api/health until the server responds, then open the default browser."""
    health_url = f"{URL}/api/health"
    for _ in range(40):
        try:
            with urllib.request.urlopen(health_url, timeout=1) as resp:
                if resp.status == 200:
                    webbrowser.open(URL)
                    return
        except Exception:
            time.sleep(0.35)


def main() -> None:
    print()
    print("=" * 64)
    print("  AquaSense AI — Surface Water Quality Classification")
    print("=" * 64)

    if not MODEL_PATH.is_file():
        print(f"\n[ERROR] Model file not found at:\n  {MODEL_PATH}\n")
        print("Place 'aquasense_model_bundle.joblib' inside 'backend/models/' and retry.")
        sys.exit(1)

    try:
        import sklearn
        print(f"\n  Python  : {sys.version.split()[0]}  |  scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("\n[ERROR] Dependencies not installed. Run:\n  pip install -r requirements.txt\n")
        sys.exit(1)

    try:
        import uvicorn
    except ImportError:
        print("\n[ERROR] uvicorn is not installed. Run:\n  pip install -r requirements.txt\n")
        sys.exit(1)

    print(f"\n  Model   : {MODEL_PATH.relative_to(ROOT_DIR)}")
    print(f"  Web UI  : {URL}")
    print(f"  API Doc : {URL}/docs")
    print(f"  Health  : {URL}/api/health")
    print("\n  Press Ctrl+C to stop the server.\n")
    print("=" * 64)
    print()

    if os.environ.get("AQUASENSE_NO_BROWSER") != "1":
        threading.Thread(target=_open_browser_when_ready, daemon=True).start()

    # Ensure the project root is importable for "backend.main:app"
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    uvicorn.run("backend.main:app", host=HOST, port=PORT, reload=False)


if __name__ == "__main__":
    main()
