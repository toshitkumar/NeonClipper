import argparse
from pathlib import Path
from core.downloader import download_youtube_video
from core.facecam_detector import detect_facecam
from core.processor import ProcessConfig, process_video, strip_video_metadata


def main():
    parser = argparse.ArgumentParser(
        description="NeonClipper CLI — Remove facecam & add animated @TechwithToshit Subscribe overlay"
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--url", help="YouTube video URL to download and process")
    src.add_argument("--input", help="Local video file path")

    parser.add_argument("--output", default="outputs/gameplay_output.mp4", help="Output MP4 path")
    parser.add_argument(
        "--mode",
        default="crop_16_9",
        choices=["crop_16_9", "crop_9_16", "crop_auto", "blur", "inpaint", "face_swap"],
        help="Facecam removal / face swap mode (default: crop_16_9)",
    )
    parser.add_argument("--face-image", help="Replacement face photo path (required for --mode face_swap)")
    parser.add_argument("--handle", default="@TechwithToshit", help="Channel handle for subscribe animation")
    parser.add_argument("--no-subscribe", action="store_true", help="Disable subscribe overlay")
    parser.add_argument("--position", default="bottom-center", choices=["bottom-center", "bottom-left", "bottom-right", "top-center"])
    parser.add_argument("--start", type=float, default=None, help="Clip start time (seconds)")
    parser.add_argument("--end", type=float, default=None, help="Clip end time (seconds)")
    parser.add_argument("--facecam-box", help="Optional manual box x,y,w,h (overrides auto-detect)")
    parser.add_argument("--keep-metadata", action="store_true", help="Keep original metadata instead of stripping it")
    parser.add_argument("--strip-only", action="store_true", help="Only strip all metadata losslessly without re-encoding")
    parser.add_argument(
        "--content-id",
        default="subtle",
        choices=["off", "subtle", "medium"],
        help="Content ID / fingerprint transform strength (default: subtle)",
    )
    args = parser.parse_args()

    if args.url:
        print(f"Downloading YouTube video: {args.url}")
        input_path = download_youtube_video(
            args.url,
            Path("downloads"),
            progress_callback=lambda pct, msg: print(f"\r[{pct:5.1f}%] {msg}", end="", flush=True),
        )
        print(f"\nDownloaded: {input_path}")
    else:
        input_path = Path(args.input)

    if args.strip_only:
        out = strip_video_metadata(input_path, Path(args.output))
        print(f"Stripped all metadata and saved to: {out}")
        return

    if args.facecam_box:
        x, y, w, h = [int(v.strip()) for v in args.facecam_box.split(",")]
        facecam = {"x": x, "y": y, "w": w, "h": h}
    else:
        print("Auto-detecting facecam region...")
        facecam = detect_facecam(input_path)
        print(f"Detected facecam: {facecam}")

    cfg = ProcessConfig(
        input_path=input_path,
        output_path=Path(args.output),
        facecam_box=facecam,
        removal_mode=args.mode,
        handle=args.handle,
        subscribe_enabled=not args.no_subscribe,
        subscribe_position=args.position,
        start_sec=args.start,
        end_sec=args.end,
        strip_metadata=not args.keep_metadata,
        content_id_mode=args.content_id,
        swap_face_path=Path(args.face_image) if args.face_image else None,
    )

    out = process_video(
        cfg,
        progress_callback=lambda pct, msg: print(f"\r[{pct:5.1f}%] {msg}", end="", flush=True),
    )
    print(f"\nSaved gameplay video to: {out}")


if __name__ == "__main__":
    main()
