from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


def _snap_corner(cx: float, cy: float, width: int, height: int) -> str:
    horiz = "left" if cx < width * 0.5 else "right"
    vert = "top" if cy < height * 0.5 else "bottom"
    return f"{vert}-{horiz}"


def compute_smart_crop(
    frame_w: int,
    frame_h: int,
    facecam_box: Dict[str, int],
    target_aspect: str = "16:9",
) -> Dict[str, int]:
    """
    Compute a clean gameplay crop rectangle that completely excludes the facecam box.
    Supports target_aspect: '16:9', '9:16', or 'auto' (largest clean rectangle).
    """
    fx, fy, fw, fh = (
        facecam_box["x"],
        facecam_box["y"],
        facecam_box["w"],
        facecam_box["h"],
    )

    if fw <= 0 or fh <= 0:
        if target_aspect == "9:16":
            cw = min(frame_w, int(frame_h * 9 / 16))
            ch = int(cw * 16 / 9)
            return {"x": (frame_w - cw) // 2, "y": (frame_h - ch) // 2, "w": cw, "h": ch}
        return {"x": 0, "y": 0, "w": frame_w, "h": frame_h}

    # Candidate 1: Exclude facecam horizontally (keep left or right side)
    # Candidate 2: Exclude facecam vertically (keep top or bottom side)
    candidates: List[Tuple[int, int, int, int]] = []

    # Left of facecam
    if fx > frame_w * 0.35:
        candidates.append((0, 0, fx, frame_h))
    # Right of facecam
    if (frame_w - (fx + fw)) > frame_w * 0.35:
        candidates.append((fx + fw, 0, frame_w - (fx + fw), frame_h))
    # Above facecam
    if fy > frame_h * 0.35:
        candidates.append((0, 0, frame_w, fy))
    # Below facecam
    if (frame_h - (fy + fh)) > frame_h * 0.35:
        candidates.append((0, fy + fh, frame_w, frame_h - (fy + fh)))

    if not candidates:
        # Fallback: crop out the corner/strip with maximum remaining area
        candidates = [
            (0, 0, max(1, fx), frame_h),
            (fx + fw, 0, max(1, frame_w - (fx + fw)), frame_h),
            (0, 0, frame_w, max(1, fy)),
            (0, fy + fh, frame_w, max(1, frame_h - (fy + fh))),
        ]

    if target_aspect == "16:9":
        ratio = 16.0 / 9.0
    elif target_aspect == "9:16":
        ratio = 9.0 / 16.0
    else:
        ratio = None

    best_rect = None
    best_area = -1

    for cx, cy, cw, ch in candidates:
        if cw < 64 or ch < 64:
            continue
        if ratio is not None:
            if cw / ch > ratio:
                new_h = ch
                new_w = int(ch * ratio)
            else:
                new_w = cw
                new_h = int(cw / ratio)
            # Center inside the candidate clean region
            rx = cx + (cw - new_w) // 2
            ry = cy + (ch - new_h) // 2
            rw, rh = new_w, new_h
        else:
            rx, ry, rw, rh = cx, cy, cw, ch

        area = rw * rh
        if area > best_area:
            best_area = area
            best_rect = (rx, ry, rw, rh)

    if best_rect is None:
        return {"x": 0, "y": 0, "w": frame_w, "h": frame_h}

    rx, ry, rw, rh = best_rect
    # Ensure even dimensions for h264 compatibility
    rw = max(2, rw - (rw % 2))
    rh = max(2, rh - (rh % 2))
    return {"x": rx, "y": ry, "w": rw, "h": rh}


def _detect_faces_in_frame(
    small: np.ndarray,
    frame_w: int,
    frame_h: int,
    scale: float,
    face_cascade=None,
) -> List[Tuple[int, int, int, int]]:
    """Detect candidate facecam regions using Haar cascade (if available) or skin-tone + rect heuristics."""
    results: List[Tuple[int, int, int, int]] = []
    if face_cascade is not None:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(28, 28),
        )
        for (fx, fy, fw, fh) in faces:
            ox, oy, ow, oh = int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale)
            if ow < frame_w * 0.45 and oh < frame_h * 0.55:
                results.append((ox, oy, ow, oh))
        if results:
            return results

    # Fallback / OpenCV 5.x compatible: YCrCb skin-tone blob detection in corner/edge regions
    ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(ycrcb, np.array([40, 133, 77]), np.array([255, 173, 127]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sh, sw = small.shape[:2]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (sw * sh) * 0.002 or area > (sw * sh) * 0.12:
            continue
        fx, fy, fw, fh = cv2.boundingRect(cnt)
        aspect = fw / max(1, fh)
        if 0.5 <= aspect <= 1.8:
            ox, oy, ow, oh = int(fx / scale), int(fy / scale), int(fw / scale), int(fh / scale)
            results.append((ox, oy, ow, oh))
    return results


def detect_facecam(video_path: str | Path, sample_count: int = 12) -> Dict:
    """
    Sample frames across the video and detect the most consistent facecam region.
    Returns dict with detected, x, y, w, h, confidence, corner, frame_w, frame_h.
    """
    face_cascade = None
    if hasattr(cv2, "CascadeClassifier"):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            face_cascade = cv2.CascadeClassifier(str(cascade_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    try:
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if total_frames <= 0:
            total_frames = 300

        indices = np.linspace(
            int(total_frames * 0.05),
            max(1, int(total_frames * 0.92)),
            num=min(sample_count, max(1, total_frames)),
            dtype=int,
        )

        detections: List[Tuple[int, int, int, int]] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue

            # Downscale for faster detection
            scale = 1.0
            if frame_w > 960:
                scale = 960.0 / frame_w
                small = cv2.resize(frame, (int(frame_w * scale), int(frame_h * scale)))
            else:
                small = frame

            detections.extend(_detect_faces_in_frame(small, frame_w, frame_h, scale, face_cascade))

        if not detections:
            # Default fallback suggestion: top-left 22% webcam box
            default_w = int(frame_w * 0.22)
            default_h = int(default_w * 9 / 16)
            return {
                "detected": False,
                "x": int(frame_w * 0.02),
                "y": int(frame_h * 0.04),
                "w": default_w,
                "h": default_h,
                "confidence": 0.0,
                "corner": "top-left",
                "frame_w": frame_w,
                "frame_h": frame_h,
            }

        # Find the tightest cluster of face detections (static facecam stays in one spot)
        centers = np.array([(x + w / 2.0, y + h / 2.0) for x, y, w, h in detections])
        best_cluster_idxs: List[int] = []
        radius = min(frame_w, frame_h) * 0.12

        for i, c in enumerate(centers):
            dists = np.linalg.norm(centers - c, axis=1)
            cluster = np.where(dists <= radius)[0].tolist()
            if len(cluster) > len(best_cluster_idxs):
                best_cluster_idxs = cluster

        cluster_boxes = [detections[i] for i in best_cluster_idxs]
        med_x = float(np.median([b[0] for b in cluster_boxes]))
        med_y = float(np.median([b[1] for b in cluster_boxes]))
        med_w = float(np.median([b[2] for b in cluster_boxes]))
        med_h = float(np.median([b[3] for b in cluster_boxes]))

        # Expand face box to typical webcam overlay size (approx 2.6x width, 2.2x height)
        cam_w = int(min(frame_w * 0.40, max(med_w * 2.6, frame_w * 0.16)))
        cam_h = int(min(frame_h * 0.45, max(med_h * 2.3, cam_w * 9 / 16)))

        face_cx = med_x + med_w / 2.0
        face_cy = med_y + med_h / 2.0

        cam_x = int(max(0, min(frame_w - cam_w, face_cx - cam_w / 2.0)))
        cam_y = int(max(0, min(frame_h - cam_h, face_cy - cam_h * 0.42)))

        # Snap to edge if very close to frame border
        if cam_x < frame_w * 0.04:
            cam_x = 0
        elif frame_w - (cam_x + cam_w) < frame_w * 0.04:
            cam_x = frame_w - cam_w

        if cam_y < frame_h * 0.04:
            cam_y = 0
        elif frame_h - (cam_y + cam_h) < frame_h * 0.04:
            cam_y = frame_h - cam_h

        confidence = min(1.0, len(cluster_boxes) / max(1.0, sample_count * 0.5))
        return {
            "detected": True,
            "x": cam_x,
            "y": cam_y,
            "w": cam_w,
            "h": cam_h,
            "confidence": round(confidence, 2),
            "corner": _snap_corner(face_cx, face_cy, frame_w, frame_h),
            "frame_w": frame_w,
            "frame_h": frame_h,
        }
    finally:
        cap.release()
