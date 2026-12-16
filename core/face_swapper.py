import base64
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model

MODELS_DIR = (
    (Path(sys.executable).resolve().parent / "models")
    if getattr(sys, "frozen", False)
    else (Path(__file__).resolve().parent.parent / "models")
)
INSWAPPER_PATH = MODELS_DIR / "inswapper_128.onnx"

_FACE_APP: Optional[FaceAnalysis] = None
_SWAPPER = None


@dataclass
class SourceFaceBundle:
    face: object
    img: np.ndarray
    hair_mask: np.ndarray  # float32 [H, W, 1] in [0, 1] covering upper head + hair
    full_head_mask: np.ndarray  # float32 [H, W, 1] in [0, 1] covering full face + hair + chin


def _get_providers():
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _ensure_models():
    global _FACE_APP, _SWAPPER
    if _FACE_APP is None:
        providers = _get_providers()
        app = FaceAnalysis(name="buffalo_l", root=str(MODELS_DIR), providers=providers)
        app.prepare(ctx_id=0, det_size=(320, 320))
        _FACE_APP = app

    if _SWAPPER is None:
        if not INSWAPPER_PATH.exists():
            import urllib.request

            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            url = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
            urllib.request.urlretrieve(url, str(INSWAPPER_PATH))
        providers = _get_providers()
        _SWAPPER = get_model(str(INSWAPPER_PATH), providers=providers)

    return _FACE_APP, _SWAPPER


def _extract_hair_mask(img: np.ndarray, face) -> np.ndarray:
    """Segment the source person's hair & upper head from the background using GrabCut."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in face.bbox]
    fw, fh = max(1, x2 - x1), max(1, y2 - y1)

    # Expanded rect to include full hair above and beside the face
    rx1 = max(0, int(x1 - fw * 0.35))
    ry1 = max(0, int(y1 - fh * 0.65))
    rx2 = min(w - 1, int(x2 + fw * 0.35))
    ry2 = min(h - 1, int(y2 + fh * 0.08))

    gc_mask = np.zeros((h, w), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    rect = (rx1, ry1, max(10, rx2 - rx1), max(10, ry2 - ry1))
    try:
        cv2.grabCut(img, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(
            np.float32
        )
    except Exception:
        fg = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(
            fg,
            ((x1 + x2) // 2, int(y1 + fh * 0.15)),
            (int(fw * 0.65), int(fh * 0.75)),
            0,
            0,
            360,
            1.0,
            -1,
        )

    # Restrict strictly above eyebrows so hair transfer never smears over cheeks/ears/headphones
    eye_y = int((face.kps[0][1] + face.kps[1][1]) * 0.5)
    brow_y = max(ry1 + 4, int(eye_y - fh * 0.12))
    vert_weight = np.zeros((h, w), dtype=np.float32)
    vert_weight[ry1:brow_y, :] = 1.0
    if eye_y > brow_y:
        ramp = np.linspace(1.0, 0.0, eye_y - brow_y, dtype=np.float32)[:, None]
        vert_weight[brow_y:eye_y, :] = ramp

    hair = fg * vert_weight
    k = max(5, (min(fw, fh) // 10) | 1)
    hair = cv2.GaussianBlur(hair, (k, k), 0)

    # Full head mask (face + hair + jawline, cleanly feathered)
    full_head = fg.copy()
    full_head[int(min(h, y2 + fh * 0.06)) :, :] = 0.0
    full_head = cv2.GaussianBlur(full_head, (k, k), 0)
    return hair[:, :, None], full_head[:, :, None]


def extract_source_face(image_path: str | Path) -> SourceFaceBundle:
    """Load target replacement face embedding + hair/head mask from a photo."""
    app, _ = _ensure_models()
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read face photo: {image_path}")
    used_img = img
    faces = app.get(img)
    if not faces:
        h, w = img.shape[:2]
        pad = max(64, int(max(h, w) * 0.5))
        used_img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        faces = app.get(used_img)
    if not faces:
        raise ValueError("No face detected in the uploaded photo. Please use a clear front-facing photo.")

    faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    best_face = faces[0]
    hair_mask, full_head_mask = _extract_hair_mask(used_img, best_face)
    return SourceFaceBundle(face=best_face, img=used_img, hair_mask=hair_mask, full_head_mask=full_head_mask)


def _sharpen_face_region(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """Apply subtle unsharp masking inside the swapped face region for crisp 1080p integration."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(fw, x2)
    y2 = min(fh, y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return frame

    roi = frame[y1:y2, x1:x2]
    blur = cv2.GaussianBlur(roi, (0, 0), 1.2)
    sharp = cv2.addWeighted(roi, 1.28, blur, -0.28, 0)

    rh, rw = roi.shape[:2]
    mask = np.zeros((rh, rw), dtype=np.float32)
    cv2.ellipse(
        mask,
        (rw // 2, rh // 2),
        (max(1, int(rw * 0.42)), max(1, int(rh * 0.44))),
        0,
        0,
        360,
        1.0,
        -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), max(3.0, min(rw, rh) * 0.08))[:, :, None]
    blended = (roi.astype(np.float32) * (1.0 - mask) + sharp.astype(np.float32) * mask).astype(np.uint8)
    frame[y1:y2, x1:x2] = blended
    return frame


def _match_lighting_lab(src_bgr: np.ndarray, dst_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Match L-channel brightness/contrast of warped source to destination around the face/head."""
    m = (mask[:, :, 0] > 0.15)
    if np.count_nonzero(m) < 50:
        return src_bgr
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dst_lab = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Match L (lightness) gently (60% blend toward target lighting)
    s_l = src_lab[:, :, 0]
    d_l = dst_lab[:, :, 0]
    s_mean, s_std = float(np.mean(s_l[m])), max(1.0, float(np.std(s_l[m])))
    d_mean, d_std = float(np.mean(d_l[m])), max(1.0, float(np.std(d_l[m])))
    matched_l = (s_l - s_mean) * (d_std / s_std) + d_mean
    src_lab[:, :, 0] = np.clip(s_l * 0.4 + matched_l * 0.6, 0, 255)
    return cv2.cvtColor(src_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _transfer_region(
    frame: np.ndarray,
    target_face,
    source_bundle: SourceFaceBundle,
    mask: np.ndarray,
    opacity: float = 0.92,
) -> np.ndarray:
    """Warp and blend a masked region (hair or full head) from source_bundle onto target_face."""
    src_kps = np.array(source_bundle.face.kps, dtype=np.float32)
    dst_kps = np.array(target_face.kps, dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(src_kps, dst_kps, method=cv2.LMEDS)
    if M is None:
        return frame

    fh, fw = frame.shape[:2]
    warped_img = cv2.warpAffine(
        source_bundle.img, M, (fw, fh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    )
    warped_mask = cv2.warpAffine(
        mask, M, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
    )
    if warped_mask.ndim == 2:
        warped_mask = warped_mask[:, :, None]

    warped_img = _match_lighting_lab(warped_img, frame, warped_mask)
    alpha = np.clip(warped_mask * opacity, 0.0, 1.0)
    out = (frame.astype(np.float32) * (1.0 - alpha) + warped_img.astype(np.float32) * alpha).astype(np.uint8)
    return out


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _crop_thumb_b64(frame: np.ndarray, bbox: np.ndarray) -> str:
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    cx1, cy1 = max(0, int(x1 - w * 0.35)), max(0, int(y1 - h * 0.40))
    cx2, cy2 = min(fw, int(x2 + w * 0.35)), min(fh, int(y2 + h * 0.45))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return ""
    crop = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return ("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")) if ok else ""


def analyze_video_characters(video_path: str | Path, sample_count: int = 10) -> List[Dict]:
    """
    Sample frames across the video, cluster unique humans by face embedding,
    detect each person's gender (Male/Female) & age, and return thumbnail previews + embeddings.
    """
    app, _ = _ensure_models()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or 60
        indices = np.linspace(0, max(0, total - 1), num=min(sample_count, max(1, total)), dtype=int)
        clusters: List[dict] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            for face in app.get(frame):
                emb = face.normed_embedding
                if emb is None:
                    continue
                x1, y1, x2, y2 = face.bbox
                area = float((x2 - x1) * (y2 - y1))
                g_val = int(getattr(face, "gender", 1))
                a_val = int(getattr(face, "age", 25) or 25)
                best_c, best_sim = None, 0.0
                for c in clusters:
                    sim = _cosine_sim(emb, c["mean_emb"])
                    if sim > 0.40 and sim > best_sim:
                        best_sim, best_c = sim, c
                if best_c is None:
                    clusters.append({
                        "embs": [emb], "mean_emb": emb,
                        "genders": [g_val], "ages": [a_val],
                        "best_area": area, "thumb": _crop_thumb_b64(frame, face.bbox),
                    })
                else:
                    best_c["embs"].append(emb)
                    best_c["mean_emb"] = np.mean(best_c["embs"], axis=0)
                    best_c["genders"].append(g_val)
                    best_c["ages"].append(a_val)
                    if area > best_c["best_area"]:
                        best_c["best_area"] = area
                        best_c["thumb"] = _crop_thumb_b64(frame, face.bbox)

        results: List[Dict] = []
        for i, c in enumerate(clusters, start=1):
            males = sum(1 for g in c["genders"] if g == 1)
            gender = "Male" if males >= (len(c["genders"]) - males) else "Female"
            age = int(round(sum(c["ages"]) / max(1, len(c["ages"]))))
            results.append({
                "character_id": f"char_{i}",
                "label": f"Character {i}",
                "gender": gender,
                "age": age,
                "appearances": len(c["embs"]),
                "thumbnail": c["thumb"],
                "embedding": c["mean_emb"],
            })
        return results
    finally:
        cap.release()


def swap_faces_in_frame(
    frame_bgr: np.ndarray,
    source_bundle: Optional[SourceFaceBundle],
    swap_hair: bool = False,
    swap_method: str = "ai_blend",
    character_map: Optional[List[dict]] = None,
) -> np.ndarray:
    """
    Detect all faces in frame_bgr and replace them with source_bundle or per-character character_map.
    - swap_method='ai_blend': AI inswapper_128 (preserves live expressions & lip-sync) + LAB-matched hair transfer.
    - swap_method='exact': 100% identical static face + hair from uploaded photo, landmark-tracked.
    """
    app, swapper = _ensure_models()
    target_faces = app.get(frame_bgr)
    if not target_faces:
        return frame_bgr

    out = frame_bgr
    for face in target_faces:
        chosen = source_bundle
        if character_map:
            best_sim = 0.25
            matched = None
            for item in character_map:
                ref_emb = item.get("ref_emb")
                if ref_emb is None:
                    matched = item["bundle"]
                    break
                sim = _cosine_sim(face.normed_embedding, ref_emb)
                if sim > best_sim:
                    best_sim = sim
                    matched = item["bundle"]
            chosen = matched
        if chosen is None:
            continue

        if swap_method == "exact":
            mask = chosen.full_head_mask if swap_hair else chosen.hair_mask
            out = _transfer_region(out, face, chosen, mask, opacity=1.0)
        else:
            if swap_hair:
                out = _transfer_region(out, face, chosen, chosen.hair_mask, opacity=0.92)
            out = swapper.get(out, face, chosen.face, paste_back=True)
            out = _sharpen_face_region(out, face.bbox)
    return out
