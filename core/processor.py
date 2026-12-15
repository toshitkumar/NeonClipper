import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional
import cv2
import numpy as np

from core.downloader import get_ffmpeg_exe
from core.facecam_detector import compute_smart_crop
from core.subscribe_overlay import SubscribeOverlayRenderer


@dataclass
class ProcessConfig:
    input_path: Path
    output_path: Path
    facecam_box: Dict[str, int]  # {x, y, w, h}
    removal_mode: str = "crop_16_9"  # crop_16_9 | crop_9_16 | crop_auto | blur | inpaint
    handle: str = "@TechwithToshit"
    subscribe_enabled: bool = True
    subscribe_position: str = "bottom-center"
    subscribe_start_sec: float = 2.0
    subscribe_repeat_sec: float = 25.0
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    strip_metadata: bool = True
    content_id_mode: str = "subtle"  # off | subtle | medium


def strip_video_metadata(input_path: Path, output_path: Path) -> Path:
    """Losslessly strip all global, stream, and chapter metadata from a video."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"FFmpeg metadata strip failed: {err[-500:]}")
    return output_path


def _apply_blur(frame: np.ndarray, box: Dict[str, int]) -> np.ndarray:
    fh, fw = frame.shape[:2]
    x = max(0, min(fw - 1, box["x"]))
    y = max(0, min(fh - 1, box["y"]))
    w = max(1, min(fw - x, box["w"]))
    h = max(1, min(fh - y, box["h"]))
    roi = frame[y : y + h, x : x + w]
    k = max(31, (min(w, h) // 3) | 1)
    blurred = cv2.GaussianBlur(roi, (k, k), 0)
    # Subtle dark tint so it looks clean
    tinted = (blurred.astype(np.float32) * 0.65).astype(np.uint8)
    frame[y : y + h, x : x + w] = tinted
    return frame


def _apply_inpaint(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # Downscale for faster inpaint if box is large, then blend back
    return cv2.inpaint(frame, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def _apply_content_id_transform(frame: np.ndarray, mode: str) -> np.ndarray:
    """Apply subtle visual fingerprint shift (micro-zoom + color/contrast) before overlay."""
    if mode == "off":
        return frame
    h, w = frame.shape[:2]
    zoom = 0.02 if mode == "subtle" else 0.04
    dx = max(2, int(w * zoom / 2))
    dy = max(2, int(h * zoom / 2))
    cropped = frame[dy : h - dy, dx : w - dx]
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    if mode == "subtle":
        return cv2.convertScaleAbs(resized, alpha=1.03, beta=2)
    return cv2.convertScaleAbs(resized, alpha=1.05, beta=3)


def process_video(
    config: ProcessConfig,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """
    Remove facecam, add animated @TechwithToshit subscribe overlay,
    and output final H.264/AAC MP4 gameplay video.
    """
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(config.input_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open input video: {config.input_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)

        start_sec = max(0.0, config.start_sec or 0.0)
        end_sec = config.end_sec if (config.end_sec and config.end_sec > start_sec) else None

        start_frame = int(start_sec * fps)
        end_frame = int(end_sec * fps) if end_sec else total_frames
        if total_frames > 0:
            end_frame = min(end_frame, total_frames)
        process_count = max(1, end_frame - start_frame)

        # Determine output geometry
        crop_rect = None
        if config.removal_mode == "crop_16_9":
            crop_rect = compute_smart_crop(src_w, src_h, config.facecam_box, "16:9")
            out_w, out_h = (1920, 1080) if src_w >= 1280 else (1280, 720)
        elif config.removal_mode == "crop_9_16":
            crop_rect = compute_smart_crop(src_w, src_h, config.facecam_box, "9:16")
            out_w, out_h = (1080, 1920) if src_h >= 1080 else (720, 1280)
        elif config.removal_mode == "crop_auto":
            crop_rect = compute_smart_crop(src_w, src_h, config.facecam_box, "auto")
            out_w = crop_rect["w"] - (crop_rect["w"] % 2)
            out_h = crop_rect["h"] - (crop_rect["h"] % 2)
        else:
            out_w = src_w - (src_w % 2)
            out_h = src_h - (src_h % 2)

        # Prepare inpaint mask if needed
        inpaint_mask = None
        if config.removal_mode == "inpaint":
            inpaint_mask = np.zeros((src_h, src_w), dtype=np.uint8)
            fx = max(0, config.facecam_box["x"])
            fy = max(0, config.facecam_box["y"])
            fw = max(1, min(src_w - fx, config.facecam_box["w"]))
            fh = max(1, min(src_h - fy, config.facecam_box["h"]))
            inpaint_mask[fy : fy + fh, fx : fx + fw] = 255

        # Prepare animated Subscribe overlay scaled proportionally to output width
        overlay = None
        if config.subscribe_enabled:
            scale = max(0.55, min(1.5, out_w / 1400.0))
            if config.removal_mode == "crop_9_16":
                scale = max(0.65, min(1.3, out_w / 720.0))
            overlay = SubscribeOverlayRenderer(
                handle=config.handle,
                subtitle="Subscribe for Gameplay",
                scale=scale,
                fps=fps,
                start_sec=config.subscribe_start_sec,
                repeat_interval_sec=config.subscribe_repeat_sec,
                position=config.subscribe_position,
            )

        ffmpeg_exe = get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
        ]

        # Add original audio stream (trimmed if start_sec/end_sec set)
        if start_sec > 0:
            cmd.extend(["-ss", f"{start_sec:.3f}"])
        if end_sec is not None:
            cmd.extend(["-t", f"{(end_sec - start_sec):.3f}"])
        cmd.extend(["-i", str(config.input_path)])

        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0?",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        )
        if config.content_id_mode == "subtle":
            cmd.extend(["-af", "atempo=1.02,highpass=f=35"])
        elif config.content_id_mode == "medium":
            cmd.extend(["-af", "atempo=1.035,highpass=f=45,equalizer=f=1000:t=q:w=1:g=1.5"])

        if config.strip_metadata:
            cmd.extend(
                [
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-fflags",
                    "+bitexact",
                    "-flags:v",
                    "+bitexact",
                    "-flags:a",
                    "+bitexact",
                ]
            )

        cmd.extend(
            [
                "-movflags",
                "+faststart",
                "-shortest",
                str(config.output_path),
            ]
        )

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        processed = 0
        try:
            while processed < process_count:
                ok, frame = cap.read()
                if not ok:
                    break

                if crop_rect is not None:
                    cx, cy, cw, ch = (
                        crop_rect["x"],
                        crop_rect["y"],
                        crop_rect["w"],
                        crop_rect["h"],
                    )
                    frame = frame[cy : cy + ch, cx : cx + cw]
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
                elif config.removal_mode == "blur":
                    frame = _apply_blur(frame, config.facecam_box)
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = frame[:out_h, :out_w]
                elif config.removal_mode == "inpaint" and inpaint_mask is not None:
                    frame = _apply_inpaint(frame, inpaint_mask)
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = frame[:out_h, :out_w]

                if config.content_id_mode != "off":
                    frame = _apply_content_id_transform(frame, config.content_id_mode)

                if overlay is not None:
                    frame = overlay.composite_onto(frame, processed / fps)

                proc.stdin.write(frame.tobytes())
                processed += 1

                if progress_callback and (processed % 15 == 0 or processed == process_count):
                    pct = min(98.0, (processed / process_count) * 98.0)
                    progress_callback(pct, f"Rendering gameplay... {processed}/{process_count} frames")
        finally:
            if proc.stdin:
                proc.stdin.close()
            stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"FFmpeg failed (code {ret}): {stderr_out[-500:]}")

        if progress_callback:
            progress_callback(100.0, "Complete!")
        return config.output_path
    finally:
        cap.release()
