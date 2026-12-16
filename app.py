import io
import shutil
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from core.downloader import (
    download_youtube_video,
    extract_preview_frame,
    get_video_metadata,
    get_youtube_info,
)
from core.facecam_detector import compute_smart_crop, detect_facecam
from core.processor import ProcessConfig, generate_clips, process_video, strip_video_metadata
from core.subscribe_overlay import SubscribeOverlayRenderer
from core.voice_processor import VOICE_PRESETS

BASE_DIR = Path(__file__).resolve().parent
DOWNLOADS_DIR = BASE_DIR / "downloads"
OUTPUTS_DIR = BASE_DIR / "outputs"
STATIC_DIR = BASE_DIR / "static"

DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="NeonClipper — Gameplay & Facecam Remover")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory registries for active session
JOBS: Dict[str, dict] = {}
VIDEOS: Dict[str, dict] = {}
FACES: Dict[str, Path] = {}
VOICES: Dict[str, Path] = {}
CHAR_EMBS: Dict[str, dict] = {}


class YouTubeFetchRequest(BaseModel):
    url: str


class CropPreviewRequest(BaseModel):
    x: int
    y: int
    w: int
    h: int
    removal_mode: str = "crop_16_9"


class ProcessRequest(BaseModel):
    facecam_x: int
    facecam_y: int
    facecam_w: int
    facecam_h: int
    removal_mode: str = "crop_16_9"
    handle: str = "@TechwithToshit"
    subscribe_enabled: bool = True
    subscribe_position: str = "bottom-center"
    subscribe_start_sec: float = 2.0
    subscribe_repeat_sec: float = 25.0
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    strip_metadata: bool = True
    content_id_mode: str = "subtle"
    face_id: Optional[str] = None
    character_swaps: Optional[List[Dict[str, str]]] = None
    swap_hair: bool = False
    swap_method: str = "ai_blend"
    fast_face_swap: bool = True
    subscribe_style: str = "neon_pill"
    subscribe_subtitle: str = "Subscribe for Gameplay"
    subscribe_times: Optional[str] = None


class BatchClipRequest(ProcessRequest):
    clip_count: int = 3
    clip_duration_sec: float = 15.0
    clip_face_swap: bool = False
    clip_mode: str = "crop_9_16"
    voice_mode: str = "original"
    voice_name: str = "en-IN-PrabhatNeural"
    voice_script: Optional[str] = None
    voice_id: Optional[str] = None


def _update_job(job_id: str, **kwargs):
    if job_id in JOBS:
        JOBS[job_id].update(kwargs)


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>NeonClipper UI missing</h1>", status_code=500)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.post("/api/youtube/fetch")
def youtube_fetch(req: YouTubeFetchRequest):
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="YouTube URL is required.")

    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "progress": 2.0,
        "message": "Fetching YouTube metadata...",
        "video_id": None,
        "output_url": None,
        "error": None,
    }

    def _worker():
        try:
            info = get_youtube_info(url)
            _update_job(job_id, progress=8.0, message=f"Downloading: {info['title'][:45]}...")
            video_path = download_youtube_video(
                url,
                DOWNLOADS_DIR,
                progress_callback=lambda pct, msg: _update_job(
                    job_id, progress=round(8.0 + pct * 0.85, 1), message=msg
                ),
            )
            meta = get_video_metadata(video_path)
            _update_job(job_id, progress=96.0, message="Auto-detecting facecam...")
            facecam = detect_facecam(video_path)
            vid_id = uuid.uuid4().hex[:10]
            VIDEOS[vid_id] = {
                "video_id": vid_id,
                "path": video_path,
                "title": info.get("title", video_path.stem),
                "meta": meta,
                "facecam": facecam,
            }
            _update_job(
                job_id,
                status="done",
                progress=100.0,
                message="Video ready!",
                video_id=vid_id,
            )
        except Exception as exc:
            _update_job(job_id, status="error", error=str(exc), message=f"Error: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/upload-voice")
async def upload_voice(file: UploadFile = File(...)):
    """Upload and normalize a target voice sample (audio or video) for zero-shot Voice Cloning."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio file uploaded.")
    voice_id = uuid.uuid4().hex[:10]
    ext = Path(file.filename).suffix or ".wav"
    raw_dest = DOWNLOADS_DIR / f"voice_raw_{voice_id}{ext}"
    wav_dest = DOWNLOADS_DIR / f"voice_{voice_id}.wav"
    with raw_dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        from core.voice_processor import prepare_voice_sample

        prepare_voice_sample(raw_dest, wav_dest)
    except Exception as exc:
        wav_dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        raw_dest.unlink(missing_ok=True)

    VOICES[voice_id] = wav_dest
    return {"voice_id": voice_id, "filename": file.filename}


@app.post("/api/upload-face")
async def upload_face(file: UploadFile = File(...)):
    """Upload and validate a target face photo for AI Face Swap."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No face image uploaded.")
    face_id = uuid.uuid4().hex[:10]
    ext = Path(file.filename).suffix or ".jpg"
    dest = DOWNLOADS_DIR / f"face_{face_id}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        from core.face_swapper import extract_source_face

        extract_source_face(dest)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    FACES[face_id] = dest
    return {"face_id": face_id, "filename": file.filename}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    vid_id = uuid.uuid4().hex[:10]
    ext = Path(file.filename).suffix or ".mp4"
    dest = DOWNLOADS_DIR / f"upload_{vid_id}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    meta = get_video_metadata(dest)
    facecam = detect_facecam(dest)
    VIDEOS[vid_id] = {
        "video_id": vid_id,
        "path": dest,
        "title": Path(file.filename).stem,
        "meta": meta,
        "facecam": facecam,
    }
    return VIDEOS[vid_id] | {"path": str(dest)}


@app.get("/api/voices")
def list_voices():
    return VOICE_PRESETS


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found.")
    job = {k: v for k, v in JOBS[job_id].items() if k != "preview_jpg"}
    job["has_preview"] = bool(JOBS[job_id].get("preview_jpg"))
    vid_id = job.get("video_id")
    if vid_id and vid_id in VIDEOS:
        v = VIDEOS[vid_id]
        job["video"] = {
            "video_id": vid_id,
            "title": v["title"],
            "meta": v["meta"],
            "facecam": v["facecam"],
        }
    return job


@app.get("/api/jobs/{job_id}/preview.jpg")
def get_job_preview(job_id: str):
    if job_id not in JOBS or not JOBS[job_id].get("preview_jpg"):
        raise HTTPException(status_code=404, detail="Preview not ready.")
    return Response(content=JOBS[job_id]["preview_jpg"], media_type="image/jpeg")


@app.get("/api/videos/{video_id}/frame")
def get_frame(video_id: str, t: float = 2.0):
    if video_id not in VIDEOS:
        raise HTTPException(status_code=404, detail="Video not found.")
    jpg = extract_preview_frame(VIDEOS[video_id]["path"], t)
    if not jpg:
        raise HTTPException(status_code=500, detail="Could not extract frame.")
    return Response(content=jpg, media_type="image/jpeg")


@app.post("/api/videos/{video_id}/analyze-characters")
def analyze_characters(video_id: str):
    if video_id not in VIDEOS:
        raise HTTPException(status_code=404, detail="Video not found.")
    from core.face_swapper import analyze_video_characters

    raw_chars = analyze_video_characters(VIDEOS[video_id]["path"])
    CHAR_EMBS[video_id] = {c["character_id"]: c.get("embedding") for c in raw_chars}
    clean = [{k: v for k, v in c.items() if k != "embedding"} for c in raw_chars]
    return {"video_id": video_id, "characters": clean}


@app.post("/api/videos/{video_id}/detect-facecam")
def redetect_facecam(video_id: str):
    if video_id not in VIDEOS:
        raise HTTPException(status_code=404, detail="Video not found.")
    facecam = detect_facecam(VIDEOS[video_id]["path"])
    VIDEOS[video_id]["facecam"] = facecam
    return facecam


@app.post("/api/videos/{video_id}/preview-crop")
def preview_crop(video_id: str, req: CropPreviewRequest):
    if video_id not in VIDEOS:
        raise HTTPException(status_code=404, detail="Video not found.")
    meta = VIDEOS[video_id]["meta"]
    aspect = (
        "16:9"
        if req.removal_mode == "crop_16_9"
        else ("9:16" if req.removal_mode == "crop_9_16" else "auto")
    )
    crop = compute_smart_crop(
        meta["width"],
        meta["height"],
        {"x": req.x, "y": req.y, "w": req.w, "h": req.h},
        aspect,
    )
    return crop


@app.post("/api/videos/{video_id}/strip-metadata")
def strip_metadata_only(video_id: str):
    """Instantly strip all metadata from the video without re-encoding."""
    if video_id not in VIDEOS:
        raise HTTPException(status_code=404, detail="Video not found.")
    v = VIDEOS[video_id]
    out_name = f"clean_nometa_{video_id}_{uuid.uuid4().hex[:6]}.mp4"
    out_path = OUTPUTS_DIR / out_name
    strip_video_metadata(v["path"], out_path)
    return {
        "status": "done",
        "output_url": f"/api/outputs/{out_name}",
        "output_name": out_name,
    }


@app.post("/api/videos/{video_id}/batch-clip")
def start_batch_clip(video_id: str, req: BatchClipRequest):
    if video_id not in VIDEOS:
        raise HTTPException(status_code=404, detail="Video not found.")

    v = VIDEOS[video_id]
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "progress": 1.0,
        "message": "Starting Auto-Clipper...",
        "video_id": video_id,
        "output_url": None,
        "clips": [],
        "error": None,
    }

    resolved_char_swaps = []
    vid_embs = CHAR_EMBS.get(video_id, {})
    for sw in (req.character_swaps or []):
        fid = sw.get("face_id")
        cid = sw.get("character_id")
        if fid and fid in FACES:
            resolved_char_swaps.append({
                "character_id": cid,
                "face_path": FACES[fid],
                "ref_emb": vid_embs.get(cid),
            })

    base_cfg = ProcessConfig(
        input_path=v["path"],
        output_path=OUTPUTS_DIR / f"clip_{video_id}_{job_id}.mp4",
        facecam_box={"x": req.facecam_x, "y": req.facecam_y, "w": req.facecam_w, "h": req.facecam_h},
        removal_mode=req.clip_mode,
        handle=req.handle or "@TechwithToshit",
        subscribe_enabled=req.subscribe_enabled,
        subscribe_position=req.subscribe_position,
        subscribe_start_sec=req.subscribe_start_sec,
        subscribe_repeat_sec=req.subscribe_repeat_sec,
        strip_metadata=req.strip_metadata,
        content_id_mode=req.content_id_mode,
        swap_face_path=FACES.get(req.face_id) if req.face_id else None,
        character_swaps=resolved_char_swaps or None,
        swap_hair=req.swap_hair,
        swap_method=req.swap_method,
        fast_face_swap=req.fast_face_swap,
        subscribe_style=req.subscribe_style,
        subscribe_subtitle=req.subscribe_subtitle,
        subscribe_times=req.subscribe_times,
        voice_mode=req.voice_mode,
        voice_name=req.voice_name,
        voice_script=req.voice_script,
        voice_sample_path=VOICES.get(req.voice_id) if req.voice_id else None,
    )

    def _on_frame(frame):
        import cv2

        h, w = frame.shape[:2]
        small = cv2.resize(frame, (540, int(h * (540.0 / w)))) if w > 540 else frame
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            _update_job(job_id, preview_jpg=buf.tobytes())

    def _worker():
        try:
            clips = generate_clips(
                base_cfg,
                OUTPUTS_DIR,
                f"batch_{video_id}_{job_id}",
                clip_count=req.clip_count,
                clip_duration_sec=req.clip_duration_sec,
                clip_face_swap=req.clip_face_swap,
                clip_mode=req.clip_mode,
                progress_callback=lambda pct, msg: _update_job(job_id, progress=round(pct, 1), message=msg),
                frame_callback=_on_frame,
            )
            for c in clips:
                c["output_url"] = f"/api/outputs/{c['output_name']}"
            _update_job(
                job_id,
                status="done",
                progress=100.0,
                message=f"Created {len(clips)} clip(s)!",
                output_url=clips[0]["output_url"] if clips else None,
                clips=clips,
            )
        except Exception as exc:
            _update_job(job_id, status="error", error=str(exc), message=f"Error: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/videos/{video_id}/process")
def start_process(video_id: str, req: ProcessRequest):
    if video_id not in VIDEOS:
        raise HTTPException(status_code=404, detail="Video not found.")

    v = VIDEOS[video_id]
    job_id = uuid.uuid4().hex[:10]
    out_name = f"gameplay_{video_id}_{job_id}.mp4"
    out_path = OUTPUTS_DIR / out_name

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "progress": 1.0,
        "message": "Starting video pipeline...",
        "video_id": video_id,
        "output_url": None,
        "output_name": out_name,
        "error": None,
    }

    resolved_char_swaps = []
    vid_embs = CHAR_EMBS.get(video_id, {})
    for sw in (req.character_swaps or []):
        fid = sw.get("face_id")
        cid = sw.get("character_id")
        if fid and fid in FACES:
            resolved_char_swaps.append({
                "character_id": cid,
                "face_path": FACES[fid],
                "ref_emb": vid_embs.get(cid),
            })

    cfg = ProcessConfig(
        input_path=v["path"],
        output_path=out_path,
        facecam_box={
            "x": req.facecam_x,
            "y": req.facecam_y,
            "w": req.facecam_w,
            "h": req.facecam_h,
        },
        removal_mode=req.removal_mode,
        handle=req.handle or "@TechwithToshit",
        subscribe_enabled=req.subscribe_enabled,
        subscribe_position=req.subscribe_position,
        subscribe_start_sec=req.subscribe_start_sec,
        subscribe_repeat_sec=req.subscribe_repeat_sec,
        start_sec=req.start_sec,
        end_sec=req.end_sec,
        strip_metadata=req.strip_metadata,
        content_id_mode=req.content_id_mode,
        swap_face_path=FACES.get(req.face_id) if req.face_id else None,
        character_swaps=resolved_char_swaps or None,
        swap_hair=req.swap_hair,
        swap_method=req.swap_method,
        fast_face_swap=req.fast_face_swap,
        subscribe_style=req.subscribe_style,
        subscribe_subtitle=req.subscribe_subtitle,
        subscribe_times=req.subscribe_times,
        voice_mode=req.voice_mode,
        voice_name=req.voice_name,
        voice_script=req.voice_script,
        voice_sample_path=VOICES.get(req.voice_id) if req.voice_id else None,
    )

    def _on_frame(frame):
        import cv2

        h, w = frame.shape[:2]
        if w > 540:
            scale = 540.0 / w
            small = cv2.resize(frame, (540, int(h * scale)))
        else:
            small = frame
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            _update_job(job_id, preview_jpg=buf.tobytes())

    def _worker():
        try:
            process_video(
                cfg,
                progress_callback=lambda pct, msg: _update_job(
                    job_id, progress=round(pct, 1), message=msg
                ),
                frame_callback=_on_frame,
            )
            _update_job(
                job_id,
                status="done",
                progress=100.0,
                message="Gameplay video rendered!",
                output_url=f"/api/outputs/{out_name}",
            )
        except Exception as exc:
            _update_job(job_id, status="error", error=str(exc), message=f"Error: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/outputs/{filename}")
def serve_output(filename: str):
    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output file not found.")
    return FileResponse(str(path), media_type="video/mp4", filename=filename)


@app.get("/api/subscribe-preview.gif")
def subscribe_preview(
    handle: str = "@TechwithToshit",
    style: str = "neon_pill",
    subtitle: str = "Subscribe for Gameplay",
):
    """Generate an animated GIF preview of the Subscribe widget."""
    renderer = SubscribeOverlayRenderer(
        handle=handle or "@TechwithToshit",
        subtitle=subtitle or "Subscribe for Gameplay",
        scale=0.68,
        fps=15.0,
        cycle_duration=5.0,
        style=style or "neon_pill",
    )
    frames = []
    for idx in range(0, len(renderer._cycle_frames)):
        t = idx / 15.0
        pil_img = renderer._render_frame_at(t)
        # Composite onto dark studio background for clean GIF preview
        bg = Image.new("RGBA", pil_img.size, (14, 17, 26, 255))
        bg.alpha_composite(pil_img)
        frames.append(bg.convert("RGB"))

    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / 15),
        loop=0,
    )
    return Response(content=buf.getvalue(), media_type="image/gif")


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", 8765))
    host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    uvicorn.run("app:app", host=host, port=port, reload=False)
