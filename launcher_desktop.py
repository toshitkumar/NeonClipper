import os
import sys
import threading
import time
import webbrowser
from pathlib import Path


def _get_base_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def _get_data_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def main():
    base_dir = _get_base_dir()
    data_dir = _get_data_dir()

    # Ensure writable runtime folders next to the .exe
    (data_dir / "downloads").mkdir(parents=True, exist_ok=True)
    (data_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (data_dir / "models").mkdir(parents=True, exist_ok=True)

    # Point working directory to data_dir while keeping bundled static/ on sys.path
    os.chdir(str(data_dir))
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    import uvicorn
    import app as nc_app

    # Ensure FastAPI serves bundled static/index.html when frozen
    nc_app.STATIC_DIR = base_dir / "static"
    nc_app.DOWNLOADS_DIR = data_dir / "downloads"
    nc_app.OUTPUTS_DIR = data_dir / "outputs"

    port = int(os.environ.get("PORT", 8765))
    url = f"http://127.0.0.1:{port}"

    def _open_browser():
        time.sleep(1.5)
        webbrowser.open(url)

    threading.Thread(target=_open_browser, daemon=True).start()
    print(f"NeonClipper Studio running at {url}")
    print("Close this window to stop NeonClipper.")
    uvicorn.run(nc_app.app, host="127.0.0.1", port=port, reload=False, log_level="warning")


if __name__ == "__main__":
    main()
