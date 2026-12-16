import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean sans-serif font on Windows/Linux, falling back to default."""
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _ease_in_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t ** 3


def _draw_bell(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, angle_deg: float, color: Tuple[int, int, int, int]):
    """Draw a stylized notification bell icon rotated around (cx, cy)."""
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    def rot(px: float, py: float) -> Tuple[float, float]:
        return (cx + px * cos_a - py * sin_a, cy + px * sin_a + py * cos_a)

    # Bell body polygon
    pts = [
        (-0.35 * size, 0.25 * size),
        (-0.28 * size, -0.18 * size),
        (-0.14 * size, -0.35 * size),
        (0.14 * size, -0.35 * size),
        (0.28 * size, -0.18 * size),
        (0.35 * size, 0.25 * size),
    ]
    draw.polygon([rot(x, y) for x, y in pts], fill=color)
    # Bottom rim
    draw.line(
        [rot(-0.44 * size, 0.26 * size), rot(0.44 * size, 0.26 * size)],
        fill=color,
        width=max(2, int(size * 0.12)),
    )
    # Clapper
    cl_x, cl_y = rot(0, 0.38 * size)
    r = max(2.0, size * 0.11)
    draw.ellipse([cl_x - r, cl_y - r, cl_x + r, cl_y + r], fill=color)


def _draw_cursor(draw: ImageDraw.ImageDraw, x: float, y: float, size: float, alpha: int):
    """Draw a crisp white pointer arrow with dark outline."""
    pts = [
        (x, y),
        (x, y + size * 1.05),
        (x + size * 0.28, y + size * 0.80),
        (x + size * 0.48, y + size * 1.18),
        (x + size * 0.66, y + size * 1.10),
        (x + size * 0.46, y + size * 0.72),
        (x + size * 0.82, y + size * 0.72),
    ]
    draw.polygon(pts, fill=(255, 255, 255, alpha), outline=(15, 15, 20, alpha))


class SubscribeOverlayRenderer:
    """
    Pre-renders a crisp animated YouTube Subscribe pill with @handle
    and composites it efficiently onto BGR video frames.
    """

    def __init__(
        self,
        handle: str = "@TechwithToshit",
        subtitle: str = "Subscribe for Gameplay",
        scale: float = 1.0,
        fps: float = 30.0,
        cycle_duration: float = 5.0,
        start_sec: float = 2.0,
        repeat_interval_sec: float = 25.0,
        position: str = "bottom-center",
        style: str = "neon_pill",
        custom_times: Optional[List[float]] = None,
    ):
        self.handle = handle if handle.startswith("@") else f"@{handle}"
        self.subtitle = subtitle
        self.scale = max(0.5, min(2.0, scale))
        self.fps = fps
        self.cycle_duration = cycle_duration
        self.start_sec = max(0.0, start_sec)
        self.repeat_interval_sec = repeat_interval_sec
        self.position = position
        self.style = style
        self.custom_times = sorted(set(t for t in custom_times if t >= 0)) if custom_times else None

        # Widget dimensions (drawn at 2x or native crisp resolution)
        self.w = int(590 * self.scale)
        self.h = int(112 * self.scale)
        self.pad_y = int(32 * self.scale)  # extra vertical space for slide + sparkles
        self.canvas_w = self.w + int(40 * self.scale)
        self.canvas_h = self.h + self.pad_y * 2

        self.font_handle = _load_font(int(23 * self.scale), bold=True)
        self.font_sub = _load_font(int(14 * self.scale), bold=False)
        self.font_btn = _load_font(int(16 * self.scale), bold=True)
        self.font_avatar = _load_font(int(26 * self.scale), bold=True)

        self._cycle_frames: List[Tuple[np.ndarray, np.ndarray]] = []
        self._build_cycle_cache()

    def _render_frame_at(self, t: float) -> Image.Image:
        """Render a single RGBA frame at local animation time t in [0, cycle_duration]."""
        img = Image.new("RGBA", (self.canvas_w, self.canvas_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Slide & opacity envelope
        if t < 0.55:
            p = _ease_out_cubic(t / 0.55)
            alpha_mul = p
            y_offset = (1.0 - p) * 36 * self.scale
        elif t > self.cycle_duration - 0.55:
            p = _ease_in_cubic((t - (self.cycle_duration - 0.55)) / 0.55)
            alpha_mul = 1.0 - p
            y_offset = p * 36 * self.scale
        else:
            alpha_mul = 1.0
            y_offset = 0.0

        if alpha_mul <= 0.01:
            return img

        box_x = (self.canvas_w - self.w) // 2
        box_y = self.pad_y + int(y_offset)
        radius = int(28 * self.scale)

        # Soft drop shadow
        shadow_alpha = int(115 * alpha_mul)
        draw.rounded_rectangle(
            [box_x + 3, box_y + 6, box_x + self.w + 3, box_y + self.h + 6],
            radius=radius,
            fill=(0, 0, 0, shadow_alpha),
        )

        # Pill background & border based on selected style
        bg_alpha = int(235 * alpha_mul)
        border_alpha = int(195 * alpha_mul)
        if self.style == "youtube_red":
            bg_fill = (248, 250, 252, bg_alpha)
            border_col = (255, 0, 51, border_alpha)
            handle_col = (15, 23, 42, int(255 * alpha_mul))
            sub_col = (100, 116, 139, int(230 * alpha_mul))
        elif self.style == "minimal_bell":
            bg_fill = (10, 12, 18, int(215 * alpha_mul))
            border_col = (255, 36, 85, border_alpha)
            handle_col = (255, 255, 255, int(255 * alpha_mul))
            sub_col = (255, 130, 155, int(230 * alpha_mul))
        else:  # neon_pill
            bg_fill = (16, 18, 28, bg_alpha)
            border_col = (0, 229, 255, border_alpha)
            handle_col = (255, 255, 255, int(255 * alpha_mul))
            sub_col = (165, 220, 240, int(230 * alpha_mul))

        draw.rounded_rectangle(
            [box_x, box_y, box_x + self.w, box_y + self.h],
            radius=radius,
            fill=bg_fill,
            outline=border_col,
            width=max(2, int(2.5 * self.scale)),
        )

        # Channel Avatar Circle (left)
        av_r = int(30 * self.scale)
        av_cx = box_x + int(46 * self.scale)
        av_cy = box_y + self.h // 2
        draw.ellipse(
            [av_cx - av_r, av_cy - av_r, av_cx + av_r, av_cy + av_r],
            fill=(255, 36, 66, int(255 * alpha_mul)),
            outline=(255, 255, 255, int(210 * alpha_mul)),
            width=max(2, int(2 * self.scale)),
        )
        initial = self.handle[1].upper() if len(self.handle) > 1 else "T"
        draw.text(
            (av_cx, av_cy),
            initial,
            font=self.font_avatar,
            fill=(255, 255, 255, int(255 * alpha_mul)),
            anchor="mm",
        )

        # Handle & Subtitle text (vertically centered in pill)
        text_x = av_cx + av_r + int(16 * self.scale)
        mid_y = box_y + self.h // 2
        draw.text(
            (text_x, mid_y - int(14 * self.scale)),
            self.handle,
            font=self.font_handle,
            fill=handle_col,
            anchor="lm",
        )
        draw.text(
            (text_x, mid_y + int(16 * self.scale)),
            self.subtitle,
            font=self.font_sub,
            fill=sub_col,
            anchor="lm",
        )

        # Subscribe Button (right)
        click_t = 1.55
        is_clicked = t >= click_t
        btn_scale = 1.0
        if 1.45 <= t < 1.60:
            btn_scale = 0.92
        elif 1.60 <= t < 1.80:
            btn_scale = 1.06 - 0.06 * ((t - 1.60) / 0.20)

        btn_w = int(168 * self.scale * btn_scale)
        btn_h = int(46 * self.scale * btn_scale)
        btn_cx = box_x + self.w - int(104 * self.scale)
        btn_cy = box_y + self.h // 2
        bx0, by0 = btn_cx - btn_w // 2, btn_cy - btn_h // 2
        bx1, by1 = btn_cx + btn_w // 2, btn_cy + btn_h // 2

        if not is_clicked:
            btn_color = (255, 0, 51, int(255 * alpha_mul))
            btn_text = "SUBSCRIBE"
            txt_color = (255, 255, 255, int(255 * alpha_mul))
        else:
            btn_color = (48, 52, 68, int(255 * alpha_mul))
            btn_text = "SUBSCRIBED"
            txt_color = (225, 232, 245, int(255 * alpha_mul))

        draw.rounded_rectangle(
            [bx0, by0, bx1, by1],
            radius=int(22 * self.scale),
            fill=btn_color,
        )
        draw.text(
            (btn_cx - (int(14 * self.scale) if is_clicked else 0), btn_cy),
            btn_text,
            font=self.font_btn,
            fill=txt_color,
            anchor="mm",
        )

        # Bell wiggle after click
        if is_clicked:
            bell_age = t - click_t
            wiggle = 0.0
            if bell_age < 1.1:
                wiggle = math.sin(bell_age * 24.0) * 18.0 * max(0.0, 1.0 - bell_age / 1.1)
            bell_cx = bx1 - int(22 * self.scale)
            _draw_bell(
                draw,
                bell_cx,
                btn_cy,
                size=16 * self.scale,
                angle_deg=wiggle,
                color=(255, 215, 64, int(255 * alpha_mul)),
            )

            # Burst particles around button right after click
            if bell_age < 0.55:
                p_prog = bell_age / 0.55
                p_alpha = int(255 * (1.0 - p_prog) * alpha_mul)
                for k in range(8):
                    ang = k * (math.pi / 4.0)
                    dist = (18 + 38 * p_prog) * self.scale
                    px = btn_cx + math.cos(ang) * dist
                    py = btn_cy + math.sin(ang) * dist
                    pr = max(1.5, 4.0 * (1.0 - p_prog) * self.scale)
                    col = (0, 229, 255, p_alpha) if k % 2 == 0 else (255, 215, 64, p_alpha)
                    draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=col)

        # Animated cursor moving to click
        if 0.75 <= t <= 2.15:
            if t < 1.40:
                cp = _ease_out_cubic((t - 0.75) / 0.65)
                cur_x = btn_cx + int(55 * self.scale * (1.0 - cp))
                cur_y = btn_cy + int(45 * self.scale * (1.0 - cp)) + int(6 * self.scale)
                cur_a = int(255 * cp * alpha_mul)
            elif t <= 1.75:
                cur_x = btn_cx + int(4 * self.scale)
                cur_y = btn_cy + int(6 * self.scale)
                cur_a = int(255 * alpha_mul)
            else:
                cp = (t - 1.75) / 0.40
                cur_x = btn_cx + int(4 * self.scale)
                cur_y = btn_cy + int(6 * self.scale)
                cur_a = int(255 * (1.0 - cp) * alpha_mul)
            if cur_a > 5:
                _draw_cursor(draw, cur_x, cur_y, size=22 * self.scale, alpha=cur_a)

        return img

    def _build_cycle_cache(self):
        total_cycle_frames = max(1, int(round(self.cycle_duration * self.fps)))
        for idx in range(total_cycle_frames):
            t = idx / self.fps
            rgba = np.array(self._render_frame_at(t), dtype=np.uint8)
            bgr = rgba[:, :, [2, 1, 0]]
            alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
            self._cycle_frames.append((bgr, alpha))

    def composite_onto(self, frame_bgr: np.ndarray, time_sec: float) -> np.ndarray:
        """Overlay the animated subscribe widget onto frame_bgr if active at time_sec."""
        local_t = None
        if self.custom_times:
            for st in self.custom_times:
                if st <= time_sec < st + self.cycle_duration:
                    local_t = time_sec - st
                    break
            if local_t is None:
                return frame_bgr
        else:
            if time_sec < self.start_sec:
                return frame_bgr
            elapsed = time_sec - self.start_sec
            if self.repeat_interval_sec > self.cycle_duration:
                local_t = elapsed % self.repeat_interval_sec
            else:
                local_t = elapsed
            if local_t >= self.cycle_duration:
                return frame_bgr

        idx = min(len(self._cycle_frames) - 1, max(0, int(local_t * self.fps)))
        ov_bgr, ov_alpha = self._cycle_frames[idx]

        fh, fw = frame_bgr.shape[:2]
        oh, ow = ov_bgr.shape[:2]

        if ow > fw or oh > fh:
            return frame_bgr

        margin_x = int(28 * self.scale)
        margin_y = int(12 * self.scale)

        if self.position == "bottom-left":
            x0, y0 = margin_x, fh - oh - margin_y
        elif self.position == "bottom-right":
            x0, y0 = fw - ow - margin_x, fh - oh - margin_y
        elif self.position == "top-center":
            x0, y0 = (fw - ow) // 2, margin_y
        else:  # bottom-center
            x0, y0 = (fw - ow) // 2, fh - oh - margin_y

        x0 = max(0, min(fw - ow, x0))
        y0 = max(0, min(fh - oh, y0))

        roi = frame_bgr[y0 : y0 + oh, x0 : x0 + ow].astype(np.float32)
        blended = roi * (1.0 - ov_alpha) + ov_bgr.astype(np.float32) * ov_alpha
        frame_bgr[y0 : y0 + oh, x0 : x0 + ow] = blended.astype(np.uint8)
        return frame_bgr
