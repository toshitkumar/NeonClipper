import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional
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
    swap_face_path: Optional[Path] = None
    character_swaps: Optional[List[dict]] = None  # [{character_id, face_path, ref_emb}]
    swap_hair: bool = False
    swap_method: str = "ai_blend"  # ai_blend | exact
    fast_face_swap: bool = True
    subscribe_style: str = "neon_pill"  # neon_pill | youtube_red | minimal_bell
    subscribe_subtitle: str = "Subscribe for Gameplay"
    subscribe_times: Optional[str] = None  # comma-separated seconds e.g. "2,15,30"
    voice_mode: str = "original"  # original | deep_male | high_female | gamer_crisp | robotic | ai_dub | clone_vc | clone_tts
    voice_name: str = "en-IN-PrabhatNeural"
    voice_script: Optional[str] = None
    voice_sample_path: Optional[Path] = None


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
    frame_callback: Optional[Callable[[np.ndarray], None]] = None,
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
        elif config.removal_mode == "face_swap":
            # Cap 4K/8K footage to Full HD (max 1920px) for fast, crisp Face Swap rendering
            max_dim = max(src_w, src_h)
            if max_dim > 1920:
                s = 1920.0 / max_dim
                out_w = int(src_w * s)
                out_h = int(src_h * s)
            else:
                out_w = src_w
                out_h = src_h
            out_w = max(2, out_w - (out_w % 2))
            out_h = max(2, out_h - (out_h % 2))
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

        # Prepare AI Face Swap if selected
        source_face = None
        character_map = None
        if config.removal_mode == "face_swap":
            from core.face_swapper import extract_source_face, swap_faces_in_frame

            if progress_callback:
                progress_callback(1.0, "Loading AI Face Swap models...")
            if config.character_swaps:
                character_map = []
                for sw in config.character_swaps:
                    fp = sw.get("face_path")
                    if fp and Path(fp).exists():
                        character_map.append({
                            "character_id": sw.get("character_id"),
                            "ref_emb": sw.get("ref_emb"),
                            "bundle": extract_source_face(fp),
                        })
            if not character_map:
                if not config.swap_face_path or not config.swap_face_path.exists():
                    raise ValueError("Please upload at least one replacement face photo for AI Face Swap mode.")
                source_face = extract_source_face(config.swap_face_path)

        # Speed optimization: cap 60fps to 30fps during CPU Face Swap (2x faster, audio stays synced)
        frame_step = 1
        out_fps = fps
        if config.removal_mode == "face_swap" and config.fast_face_swap and fps > 32.0:
            frame_step = max(2, int(round(fps / 30.0)))
            out_fps = fps / frame_step

        # Prepare animated Subscribe overlay scaled proportionally to output width
        overlay = None
        if config.subscribe_enabled:
            scale = max(0.55, min(1.5, out_w / 1400.0))
            if config.removal_mode == "crop_9_16" or out_h > out_w:
                scale = max(0.60, min(1.25, out_w / 720.0))
            custom_times = None
            if config.subscribe_times:
                try:
                    custom_times = [float(x.strip()) for x in config.subscribe_times.split(",") if x.strip()]
                except ValueError:
                    custom_times = None
            overlay = SubscribeOverlayRenderer(
                handle=config.handle,
                subtitle=config.subscribe_subtitle or "Subscribe for Gameplay",
                scale=scale,
                fps=out_fps,
                start_sec=config.subscribe_start_sec,
                repeat_interval_sec=config.subscribe_repeat_sec,
                position=config.subscribe_position,
                style=config.subscribe_style,
                custom_times=custom_times,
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
            f"{out_fps:.3f}",
            "-i",
            "-",
        ]

        # Audio input: Zero-Shot Voice Clone (VC/TTS), AI neural voiceover, or original video audio
        ai_audio_path = None
        if config.voice_mode == "clone_vc":
            if not config.voice_sample_path or not config.voice_sample_path.exists():
                raise ValueError("Please upload a voice sample audio file for Voice Cloning.")
            from core.voice_processor import clone_voice_vc

            if progress_callback:
                progress_callback(2.0, "Cloning voice onto video speech (ChatterboxVC)...")
            ai_audio_path = clone_voice_vc(
                config.input_path,
                config.voice_sample_path,
                config.output_path.with_suffix(".cloned.wav"),
                start_sec=start_sec,
                end_sec=end_sec,
            )
            cmd.extend(["-i", str(ai_audio_path)])
        elif config.voice_mode == "clone_tts":
            if not config.voice_sample_path or not config.voice_sample_path.exists():
                raise ValueError("Please upload a voice sample audio file for Voice Cloning.")
            if not config.voice_script or not config.voice_script.strip():
                raise ValueError("Please enter a script for Voice Clone TTS.")
            from core.voice_processor import clone_voice_tts

            if progress_callback:
                progress_callback(2.0, "Generating cloned voiceover (ChatterboxTTS)...")
            ai_audio_path = clone_voice_tts(
                config.voice_script,
                config.voice_sample_path,
                config.output_path.with_suffix(".cloned.wav"),
            )
            cmd.extend(["-i", str(ai_audio_path)])
        elif config.voice_mode == "ai_dub" and config.voice_script and config.voice_script.strip():
            from core.voice_processor import generate_ai_voiceover

            if progress_callback:
                progress_callback(2.0, "Generating AI neural voiceover...")
            ai_audio_path = generate_ai_voiceover(
                config.voice_script, config.voice_name, config.output_path.with_suffix(".voice.mp3")
            )
            cmd.extend(["-i", str(ai_audio_path)])
        else:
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

        # Build combined audio filter chain (Voice Changer + Content ID shift)
        af_parts = []
        if config.voice_mode not in ("original", "ai_dub", "clone_vc", "clone_tts"):
            from core.voice_processor import get_voice_filter

            vf = get_voice_filter(config.voice_mode)
            if vf:
                af_parts.append(vf)
        if config.content_id_mode == "subtle":
            af_parts.append("atempo=1.02,highpass=f=35")
        elif config.content_id_mode == "medium":
            af_parts.append("atempo=1.035,highpass=f=45,equalizer=f=1000:t=q:w=1:g=1.5")
        if af_parts:
            cmd.extend(["-af", ",".join(af_parts)])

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
                str(config.output_path),
            ]
        )

        stderr_tmp = tempfile.TemporaryFile()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=stderr_tmp,
        )

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        processed = 0
        read_idx = 0
        expected_out = max(1, (process_count + frame_step - 1) // frame_step)
        try:
            while read_idx < process_count:
                ok, frame = cap.read()
                if not ok:
                    break
                if read_idx % frame_step != 0:
                    read_idx += 1
                    continue
                read_idx += 1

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
                elif config.removal_mode == "face_swap" and (source_face is not None or character_map):
                    if frame.shape[1] != out_w or frame.shape[0] != out_h:
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    frame = swap_faces_in_frame(
                        frame,
                        source_face,
                        swap_hair=config.swap_hair,
                        swap_method=config.swap_method,
                        character_map=character_map,
                    )

                if config.content_id_mode != "off":
                    frame = _apply_content_id_transform(frame, config.content_id_mode)

                if overlay is not None:
                    frame = overlay.composite_onto(frame, processed / out_fps)

                try:
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                except (BrokenPipeError, OSError):
                    break
                processed += 1

                if frame_callback and (
                    config.removal_mode == "face_swap" or processed % 5 == 0 or processed == 1
                ):
                    frame_callback(frame)

                if progress_callback and (
                    config.removal_mode == "face_swap"
                    or processed % 15 == 0
                    or processed == expected_out
                ):
                    pct = min(98.0, (processed / expected_out) * 98.0)
                    progress_callback(pct, f"Rendering gameplay... {processed}/{expected_out} frames")
        finally:
            if proc.stdin:
                proc.stdin.close()
            ret = proc.wait()
            stderr_tmp.seek(0)
            stderr_out = stderr_tmp.read().decode("utf-8", errors="ignore")
            stderr_tmp.close()
            if ai_audio_path and ai_audio_path.exists():
                ai_audio_path.unlink(missing_ok=True)
            if ret != 0:
                raise RuntimeError(f"FFmpeg failed (code {ret}): {stderr_out[-500:]}")

        if progress_callback:
            progress_callback(100.0, "Complete!")
        return config.output_path
    finally:
        cap.release()


def generate_clips(
    base_config: ProcessConfig,
    output_dir: Path,
    file_prefix: str,
    clip_count: int = 3,
    clip_duration_sec: float = 15.0,
    clip_face_swap: bool = False,
    clip_mode: str = "crop_9_16",
    progress_callback: Optional[Callable[[float, str], None]] = None,
    frame_callback: Optional[Callable[[np.ndarray], None]] = None,
) -> List[dict]:
    """
    Split a video into `clip_count` clips of `clip_duration_sec` each.
    Uses `face_swap` only when `clip_face_swap=True`, otherwise uses fast `clip_mode`
    (e.g. crop_9_16, crop_16_9, blur, or keep_original).
    """
    from dataclasses import replace
    from core.downloader import get_video_metadata

    meta = get_video_metadata(base_config.input_path)
    total_dur = max(1.0, float(meta.get("duration") or 10.0))
    count = max(1, min(20, int(clip_count)))
    dur = max(1.0, min(total_dur, float(clip_duration_sec)))

    # Compute evenly spaced start timestamps across the video
    if count == 1 or total_dur <= dur:
        starts = [0.0]
    else:
        max_start = max(0.0, total_dur - dur)
        starts = [round(i * (max_start / (count - 1)), 2) for i in range(count)]

    actual_mode = "face_swap" if clip_face_swap else clip_mode
    results: List[dict] = []

    for idx, st in enumerate(starts, start=1):
        en = round(min(total_dur, st + dur), 2)
        out_name = f"{file_prefix}_clip{idx}.mp4"
        out_path = output_dir / out_name

        clip_cfg = replace(
            base_config,
            output_path=out_path,
            removal_mode=actual_mode,
            start_sec=st,
            end_sec=en,
        )

        def _clip_prog(pct: float, msg: str, c_idx: int = idx):
            if progress_callback:
                overall = ((c_idx - 1) + (pct / 100.0)) / len(starts) * 100.0
                progress_callback(min(99.0, overall), f"Clip {c_idx}/{len(starts)} ({st}s-{en}s): {msg}")

        process_video(clip_cfg, progress_callback=_clip_prog, frame_callback=frame_callback)
        results.append({
            "clip_index": idx,
            "start_sec": st,
            "end_sec": en,
            "output_name": out_name,
        })

    if progress_callback:
        progress_callback(100.0, f"Created {len(results)} clip(s)!")
    return results
