#!/usr/bin/env python3
"""
Face Video Search: Phase 1

Features:
- Search a local video or a YouTube URL.
- Use one or more reference photos of the same person.
- Detect multiple faces per frame and compare them with the target.
- Save highlighted matching frames with timestamps.
- Save CSV results and detailed terminal progress.
- Limit YouTube downloads to 720p by default.

Use only videos and reference images you are authorized to process.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import re
import shutil
import sys
import time
from pathlib import Path

LOG = logging.getLogger("face-video-search")

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".mpeg", ".mpg"
}

# Heavy libraries are loaded only when a search starts.
# This keeps "python face_video_search.py --help" quick.
av = None
cv2 = None
np = None
ort = None
FaceAnalysis = None
YoutubeDL = None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Search a local or YouTube video for a target face and save "
            "highlighted images, timestamps, CSV results, and live progress."
        )
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--video",
        type=Path,
        help="Path to a local video file",
    )
    source.add_argument(
        "--youtube-url",
        help="YouTube video URL; playlists are not expanded",
    )

    parser.add_argument(
        "--target",
        required=True,
        nargs="+",
        type=Path,
        help="One or more reference photos of the SAME person",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="Output folder (default: ./output)",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=720,
        help="Maximum YouTube video height; 0 means no limit",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.45,
        help="Initial cosine-similarity threshold from 0 to 1",
    )
    parser.add_argument(
        "--image-interval",
        type=float,
        default=1.0,
        help="Minimum seconds between saved images; 0 saves every matched frame",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Analyze every Nth decoded frame; 1 analyzes every frame",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        default=640,
        help="Face detector input size",
    )
    parser.add_argument(
        "--model",
        default="buffalo_l",
        help="InsightFace model pack name",
    )
    parser.add_argument(
        "--progress-every",
        "--log-every",
        type=int,
        default=1,
        help="Print progress every N decoded frames",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show full diagnostic information when an error occurs",
    )

    args = parser.parse_args()

    if args.max_height < 0:
        parser.error("--max-height must be 0 or greater")
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.image_interval < 0:
        parser.error("--image-interval must be 0 or greater")
    if args.frame_stride < 1:
        parser.error("--frame-stride must be at least 1")
    if args.det_size < 160:
        parser.error("--det-size must be at least 160")
    if args.progress_every < 1:
        parser.error("--progress-every must be at least 1")

    return args


def configure_logging(verbose=False):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_runtime_dependencies():
    """Import video and machine-learning dependencies for an actual search."""
    global av, cv2, np, ort, FaceAnalysis, YoutubeDL

    LOG.info("Loading video and face-recognition libraries...")

    try:
        import av as av_module
        import cv2 as cv2_module
        import numpy as np_module
        import onnxruntime as ort_module
        from insightface.app import FaceAnalysis as FaceAnalysisClass
        from yt_dlp import YoutubeDL as YoutubeDLClass

    except ImportError as exc:
        raise RuntimeError(
            "A required package is missing. Activate your .venv and run:\n"
            "python -m pip install -r requirements.txt"
        ) from exc

    av = av_module
    cv2 = cv2_module
    np = np_module
    ort = ort_module
    FaceAnalysis = FaceAnalysisClass
    YoutubeDL = YoutubeDLClass


class YtDlpLogger:
    """Send yt-dlp messages through our terminal logger."""

    def debug(self, message):
        if not message.startswith("[debug]"):
            LOG.debug("yt-dlp: %s", message)

    def warning(self, message):
        LOG.warning("yt-dlp: %s", message)

    def error(self, message):
        LOG.error("yt-dlp: %s", message)


def download_youtube_video(url, output_dir, max_height=720):
    """
    Download a YouTube video.

    Audio is not needed for frame analysis, so prefer a single video-containing
    format instead of downloading separate video and audio streams.
    """
    download_dir = output_dir / "downloads"
    download_dir.mkdir(parents=True, exist_ok=True)

    LOG.info("Source: YouTube URL")
    LOG.info("Download directory: %s", download_dir.resolve())

    if max_height:
        LOG.info("Maximum requested video height: %dp", max_height)
    else:
        LOG.warning("No resolution cap set; download may be very large")

    if not shutil.which("deno"):
        LOG.warning(
            "Deno was not found on PATH. YouTube format access may be limited. "
            "On macOS, install it with: brew install deno"
        )

    if not shutil.which("ffmpeg"):
        LOG.warning(
            "FFmpeg was not found on PATH. On macOS, install it with: "
            "brew install ffmpeg"
        )

    if max_height:
        format_selector = (
            f"bv*[height<={max_height}]/b[height<={max_height}]"
        )
    else:
        format_selector = "bv*/b"

    last_percent = -1
    last_unknown_bytes = 0

    def progress_hook(state):
        nonlocal last_percent, last_unknown_bytes

        status = state.get("status")

        if status == "downloading":
            downloaded = int(state.get("downloaded_bytes") or 0)
            total = (
                state.get("total_bytes")
                or state.get("total_bytes_estimate")
            )
            speed = state.get("speed")
            eta = state.get("eta")

            speed_text = (
                f"{speed / (1024 * 1024):.2f} MiB/s"
                if speed
                else "speed unknown"
            )
            eta_text = (
                f"ETA {int(eta)}s"
                if eta is not None
                else "ETA unknown"
            )

            if total:
                percent = min(100.0, downloaded * 100.0 / float(total))
                bucket = int(percent // 5)

                if bucket != last_percent or percent >= 100:
                    last_percent = bucket
                    message = (
                        f"YouTube download: {percent:5.1f}% | "
                        f"{downloaded / 1048576:.1f}/"
                        f"{float(total) / 1048576:.1f} MiB | "
                        f"{speed_text} | {eta_text}"
                    )
                    print("\r" + message.ljust(120), end="", flush=True)

            elif downloaded - last_unknown_bytes >= 20 * 1048576:
                last_unknown_bytes = downloaded
                message = (
                    f"YouTube download: {downloaded / 1048576:.1f} MiB | "
                    f"{speed_text} | {eta_text}"
                )
                print("\r" + message.ljust(120), end="", flush=True)

        elif status == "finished":
            print(
                "\r" + "Download stream received; checking output file...".ljust(120),
                end="",
                flush=True,
            )

        elif status == "error":
            print(
                "\r" + "A download attempt failed; yt-dlp may retry...".ljust(120),
                end="",
                flush=True,
            )

    options = {
        "format": format_selector,
        "outtmpl": str(download_dir / "%(id)s_%(format_id)s.%(ext)s"),
        "noplaylist": True,
        "progress_hooks": [progress_hook],
        "logger": YtDlpLogger(),
        "quiet": True,
        "no_warnings": False,
        "continuedl": True,
        "retries": 10,
        "fragment_retries": 10,
        "extractor_retries": 5,
        "file_access_retries": 3,
        "socket_timeout": 30,
        "concurrent_fragment_downloads": 1,
    }

    try:
        with YoutubeDL(options) as downloader:
            info = downloader.extract_info(url, download=True)

    except Exception as exc:
        print()
        raise RuntimeError(
            "YouTube download failed. Check your URL and internet connection, "
            "update yt-dlp, and confirm that you are permitted to access the "
            "video. Repeated HTTP 503 errors or timeouts may be temporary."
        ) from exc

    print()

    if not info or not info.get("id"):
        raise RuntimeError("yt-dlp did not return a usable video ID.")

    video_id = str(info["id"])

    candidates = [
        path
        for path in download_dir.glob(f"{video_id}_*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    if not candidates:
        raise FileNotFoundError(
            f"No completed video file found for ID {video_id} in "
            f"{download_dir.resolve()}"
        )

    video_path = max(candidates, key=lambda path: path.stat().st_mtime)
    LOG.info("YouTube video ready: %s", video_path.resolve())

    return video_path


def get_providers():
    """Prefer CoreML on supported Macs, CUDA where available, otherwise CPU."""
    available = ort.get_available_providers()

    if "CoreMLExecutionProvider" in available:
        providers = ["CoreMLExecutionProvider"]
        if "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")
        return providers, 0

    if "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider"]
        if "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")
        return providers, 0

    return ["CPUExecutionProvider"], -1


def embedding_for(face):
    """Return a unit-length face embedding."""
    embedding = getattr(face, "normed_embedding", None)

    if embedding is None:
        embedding = getattr(face, "embedding", None)

    if embedding is None:
        raise ValueError("Face detection returned no recognition embedding")

    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))

    if norm == 0 or not math.isfinite(norm):
        raise ValueError("Invalid face embedding")

    return vector / norm


def face_area(face):
    x1, y1, x2, y2 = np.asarray(face.bbox, dtype=float).tolist()
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def load_reference_embeddings(app, target_paths):
    """Read the reference images and extract one face embedding from each."""
    references = []

    for path in target_paths:
        path = path.expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(f"Reference image not found: {path}")

        image = cv2.imread(str(path))

        if image is None:
            raise ValueError(f"Could not read reference image: {path}")

        faces = app.get(image)

        if not faces:
            raise ValueError(
                f"No face found in {path}. Try a clearer, front-facing photo."
            )

        if len(faces) > 1:
            LOG.warning(
                "%s contains %d faces. Using the largest face. "
                "Crop to one person for best results.",
                path.name,
                len(faces),
            )

        selected_face = max(faces, key=face_area)
        references.append(embedding_for(selected_face))

        LOG.info("Loaded target reference: %s", path.name)

    return references


def format_timestamp(seconds):
    """Format seconds as HH:MM:SS.mmm."""
    milliseconds = max(0, int(round(seconds * 1000)))

    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds_int, millis = divmod(remainder, 1000)

    return f"{hours:02d}:{minutes:02d}:{seconds_int:02d}.{millis:03d}"


def safe_timestamp_for_filename(timestamp):
    return re.sub(r"[^0-9A-Za-z_-]", "-", timestamp)


def get_frame_timestamp(frame, frame_index, fps):
    """Prefer presentation timestamps, falling back to frame index / FPS."""
    if frame.pts is not None and frame.time_base is not None:
        value = float(frame.pts * frame.time_base)
        if math.isfinite(value):
            return value

    if fps and fps > 0:
        return frame_index / fps

    raise RuntimeError(
        "Could not determine a frame timestamp or FPS for this video."
    )


def estimate_frame_count(stream):
    try:
        if stream.frames and int(stream.frames) > 0:
            return int(stream.frames)
    except (TypeError, ValueError):
        pass

    try:
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration and stream.time_base
            else 0.0
        )
        fps = float(stream.average_rate) if stream.average_rate else 0.0

        if (
            duration > 0
            and fps > 0
            and math.isfinite(duration)
            and math.isfinite(fps)
        ):
            return int(round(duration * fps))

    except (TypeError, ValueError, ZeroDivisionError):
        pass

    return None


def bounding_box(face, width, height):
    x1, y1, x2, y2 = np.asarray(face.bbox, dtype=float).tolist()

    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(0, min(width - 1, int(round(x2))))
    y2 = max(0, min(height - 1, int(round(y2))))

    return x1, y1, x2, y2


def annotate_frame(frame_bgr, matches, timestamp):
    """Draw a box around every matched face and add the video timestamp."""
    result = frame_bgr.copy()
    height, width = result.shape[:2]

    for face, score in matches:
        x1, y1, x2, y2 = bounding_box(face, width, height)

        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (30, 220, 70),
            3,
        )

        label = f"TARGET MATCH {score:.3f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
        )

        label_y = max(text_height + baseline + 4, y1)

        cv2.rectangle(
            result,
            (x1, max(0, label_y - text_height - baseline - 4)),
            (
                min(width - 1, x1 + text_width + 10),
                min(height - 1, label_y + baseline),
            ),
            (30, 220, 70),
            -1,
        )

        cv2.putText(
            result,
            label,
            (x1 + 5, max(text_height, label_y - baseline)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (10, 10, 10),
            2,
            cv2.LINE_AA,
        )

    stamp = f"Timestamp: {timestamp}"
    (text_width, text_height), baseline = cv2.getTextSize(
        stamp, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    )

    x = max(8, width - text_width - 22)
    y = min(height - 8, text_height + baseline + 16)

    cv2.rectangle(
        result,
        (max(0, x - 8), max(0, y - text_height - 10)),
        (
            min(width - 1, x + text_width + 8),
            min(height - 1, y + baseline + 5),
        ),
        (20, 20, 20),
        -1,
    )

    cv2.putText(
        result,
        stamp,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return result


def run_search(args):
    # Check local inputs before starting a potentially lengthy download.
    args.output = args.output.expanduser().resolve()

    for target in args.target:
        target_path = target.expanduser()
        if not target_path.is_file():
            raise FileNotFoundError(
                f"Target image not found: {target_path.resolve()}"
            )

    if args.youtube_url:
        video_path = download_youtube_video(
            args.youtube_url,
            args.output,
            args.max_height,
        )
    else:
        video_path = args.video.expanduser().resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        LOG.info("Source: local video")

    highlight_dir = args.output / "highlighted_frames"
    highlight_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.output / "matches.csv"

    providers, ctx_id = get_providers()

    LOG.info(
        "Initializing InsightFace model '%s' with providers: %s",
        args.model,
        ", ".join(providers),
    )
    LOG.info("Reference photos supplied: %d", len(args.target))

    app = FaceAnalysis(name=args.model, providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=(args.det_size, args.det_size))

    references = load_reference_embeddings(app, args.target)

    csv_columns = [
        "frame_number",
        "timestamp",
        "timestamp_seconds",
        "similarity",
        "x1",
        "y1",
        "x2",
        "y2",
        "highlighted_image",
    ]

    decoded_frames = 0
    analyzed_frames = 0
    matched_face_rows = 0
    images_saved = 0
    last_saved_timestamp = None
    first_source_timestamp = None
    started = time.monotonic()

    LOG.info("Video: %s", video_path.resolve())
    LOG.info("Output folder: %s", args.output)
    LOG.info(
        "Threshold: %.3f | frame stride: %d | image interval: %ss",
        args.threshold,
        args.frame_stride,
        args.image_interval,
    )
    LOG.info("Progress interval: every %d decoded frame(s)", args.progress_every)

    with av.open(str(video_path)) as container:
        video_streams = [
            stream for stream in container.streams
            if stream.type == "video"
        ]

        if not video_streams:
            raise RuntimeError("No video stream was found in this input.")

        stream = video_streams[0]
        estimated_frames = estimate_frame_count(stream)

        try:
            fps = (
                float(stream.average_rate)
                if stream.average_rate is not None
                else None
            )
        except (TypeError, ValueError, ZeroDivisionError):
            fps = None

        if fps and fps > 0:
            LOG.info("Video FPS from metadata: %.3f", fps)

        LOG.info(
            "Estimated frame count: %s",
            f"{estimated_frames:,}" if estimated_frames else "unknown",
        )

        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
            writer.writeheader()
            csv_file.flush()

            for frame_index, video_frame in enumerate(container.decode(stream)):
                decoded_frames += 1
                frame_number = frame_index + 1
                analyze_this_frame = (
                    frame_index % args.frame_stride == 0
                )

                faces_detected = "n/a"
                matches_this_frame = 0

                source_time = get_frame_timestamp(
                    video_frame, frame_index, fps
                )

                if first_source_timestamp is None:
                    first_source_timestamp = source_time

                seconds = max(0.0, source_time - first_source_timestamp)
                stamp = format_timestamp(seconds)

                if analyze_this_frame:
                    analyzed_frames += 1

                    frame_bgr = video_frame.to_ndarray(format="bgr24")
                    detected_faces = app.get(frame_bgr)
                    faces_detected = len(detected_faces)

                    matched_faces = []

                    for face in detected_faces:
                        try:
                            face_embedding = embedding_for(face)
                            similarity = max(
                                float(np.dot(face_embedding, ref))
                                for ref in references
                            )
                        except (ValueError, TypeError) as exc:
                            LOG.debug(
                                "Skipping face with unusable embedding: %s",
                                exc,
                            )
                            continue

                        if similarity >= args.threshold:
                            matched_faces.append((face, similarity))

                    matches_this_frame = len(matched_faces)
                    saved_image_path = None

                    if matched_faces:
                        save_this_image = (
                            last_saved_timestamp is None
                            or args.image_interval == 0
                            or seconds - last_saved_timestamp
                            >= args.image_interval
                        )

                        if save_this_image:
                            annotated = annotate_frame(
                                frame_bgr,
                                matched_faces,
                                stamp,
                            )

                            image_name = (
                                f"frame_{frame_number:08d}_t"
                                f"{safe_timestamp_for_filename(stamp)}.jpg"
                            )

                            saved_image_path = highlight_dir / image_name

                            if not cv2.imwrite(
                                str(saved_image_path), annotated
                            ):
                                raise OSError(
                                    f"Could not save image: {saved_image_path}"
                                )

                            last_saved_timestamp = seconds
                            images_saved += 1

                            LOG.info(
                                "  -> HIGHLIGHT SAVED: %s",
                                saved_image_path.name,
                            )

                        height, width = frame_bgr.shape[:2]

                        for face, similarity in matched_faces:
                            x1, y1, x2, y2 = bounding_box(
                                face, width, height
                            )

                            writer.writerow(
                                {
                                    "frame_number": frame_number,
                                    "timestamp": stamp,
                                    "timestamp_seconds": f"{seconds:.6f}",
                                    "similarity": f"{similarity:.5f}",
                                    "x1": x1,
                                    "y1": y1,
                                    "x2": x2,
                                    "y2": y2,
                                    "highlighted_image": (
                                        str(
                                            saved_image_path.relative_to(
                                                args.output
                                            )
                                        )
                                        if saved_image_path
                                        else ""
                                    ),
                                }
                            )
                            matched_face_rows += 1

                        csv_file.flush()

                if decoded_frames % args.progress_every == 0:
                    elapsed = max(time.monotonic() - started, 0.001)
                    processing_speed = analyzed_frames / elapsed

                    total_label = (
                        f"{estimated_frames:,}"
                        if estimated_frames
                        else "?"
                    )
                    state = (
                        "ANALYZED"
                        if analyze_this_frame
                        else "SKIPPED (frame stride)"
                    )

                    LOG.info(
                        "PROGRESS | frame %s/%s | %s | timestamp=%s | "
                        "faces_detected=%s | matches_this_frame=%d | "
                        "total_match_rows=%d | highlighted_images=%d | "
                        "analyzed_frames=%d | elapsed=%.1fs | "
                        "speed=%.2f analyzed-fps",
                        f"{decoded_frames:,}",
                        total_label,
                        state,
                        stamp,
                        faces_detected,
                        matches_this_frame,
                        matched_face_rows,
                        images_saved,
                        analyzed_frames,
                        elapsed,
                        processing_speed,
                    )

    elapsed_total = max(time.monotonic() - started, 0.001)

    LOG.info("=" * 68)
    LOG.info("SEARCH COMPLETE")
    LOG.info("Decoded frames: %s", f"{decoded_frames:,}")
    LOG.info("Analyzed frames: %s", f"{analyzed_frames:,}")
    LOG.info(
        "Frames skipped by stride: %s",
        f"{decoded_frames - analyzed_frames:,}",
    )
    LOG.info(
        "Matched face detections, not unique appearances: %s",
        f"{matched_face_rows:,}",
    )
    LOG.info("Highlighted images saved: %s", f"{images_saved:,}")
    LOG.info(
        "Elapsed time: %.1fs | Average analyzed speed: %.2f FPS",
        elapsed_total,
        analyzed_frames / elapsed_total,
    )
    LOG.info("CSV results: %s", csv_path.resolve())
    LOG.info("Highlighted images: %s", highlight_dir.resolve())

    if args.youtube_url:
        LOG.info("Downloaded source video: %s", video_path.resolve())

    if matched_face_rows == 0:
        LOG.warning(
            "No matches found. Try a clearer target photo and validate "
            "the threshold. Lowering the threshold can increase false matches."
        )

    return 0


def main():
    # argparse handles --help before runtime dependencies are loaded.
    args = parse_args()
    configure_logging(args.verbose)

    try:
        load_runtime_dependencies()
        return run_search(args)

    except KeyboardInterrupt:
        LOG.warning(
            "Interrupted by user. Partial CSV and images may already exist."
        )
        return 130

    except Exception as exc:
        LOG.error("%s", exc)

        if args.verbose:
            LOG.exception("Full error details")

        return 1


if __name__ == "__main__":
    sys.exit(main())