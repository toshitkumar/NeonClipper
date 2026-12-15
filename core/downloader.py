import os
import re
import subprocess
from pathlib import Path
from typing import Callable, Optional
import imageio_ffmpeg
import yt_dlp


def get_ffmpeg_exe() -> str:
    """Return the path to the bundled ffmpeg executable."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def sanitize_filename(name: str) -> str:
    """Sanitize a string for safe filesystem usage."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip()
    return cleaned[:80] or "video"


def get_youtube_info(url: str) -> dict:
    """Fetch metadata for a YouTube URL without downloading."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return {
        "id": info.get("id", ""),
        "title": info.get("title", "YouTube Video"),
        "duration": info.get("duration") or 0,
        "uploader": info.get("uploader", ""),
        "thumbnail": info.get("thumbnail", ""),
        "width": info.get("width") or 1920,
        "height": info.get("height") or 1080,
    }


def download_youtube_video(
    url: str,
    output_dir: str | Path,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Download a YouTube video as MP4 using yt-dlp and bundled ffmpeg."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()

    def _hook(d: dict):
        if not progress_callback:
            return
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            pct = (downloaded / total * 100.0) if total > 0 else 0.0
            progress_callback(min(pct, 99.0), f"Downloading from YouTube... {pct:.1f}%")
        elif status == "finished":
            progress_callback(100.0, "Merging video & audio streams...")

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg_exe,
        "outtmpl": str(output_dir / "%(title).60s_%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        mp4_path = Path(filename).with_suffix(".mp4")
        if mp4_path.exists():
            return mp4_path
        return Path(filename)


def extract_preview_frame(video_path: str | Path, timestamp_sec: float = 2.0) -> Optional[bytes]:
    """Extract a single JPEG frame from a video at the given timestamp."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        target_frame = int(min(max(0.0, timestamp_sec) * fps, max(0, total_frames - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok:
            return None
        ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes() if ok_enc else None
    finally:
        cap.release()


def get_video_metadata(video_path: str | Path) -> dict:
    """Read basic video properties via OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration": round(duration, 2),
        }
    finally:
        cap.release()
