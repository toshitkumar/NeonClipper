import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def main():
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--name",
        "NeonClipper",
        "--onedir",
        "--add-data",
        f"{BASE_DIR / 'static'};static",
        "--add-data",
        f"{BASE_DIR / 'core'};core",
        "--collect-all",
        "imageio_ffmpeg",
        "--collect-all",
        "insightface",
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "edge_tts",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        str(BASE_DIR / "launcher_desktop.py"),
    ]
    print("Building NeonClipper.exe via PyInstaller...")
    subprocess.run(cmd, cwd=str(BASE_DIR), check=True)

    # Copy models/ next to NeonClipper.exe if present
    dist_dir = BASE_DIR / "dist" / "NeonClipper"
    src_models = BASE_DIR / "models"
    dst_models = dist_dir / "models"
    if src_models.exists() and not dst_models.exists():
        print("Copying AI models/ into dist/NeonClipper/models/...")
        shutil.copytree(src_models, dst_models)

    print(f"Done! Standalone executable at: {dist_dir / 'NeonClipper.exe'}")


if __name__ == "__main__":
    main()
