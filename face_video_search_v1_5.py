#!/usr/bin/env python3
"""Face Video Search v1.5: diagnostic candidate ranking.

This version keeps the Phase 1 search flow while adding:
- A diagnostic CSV row for every detected face, including below-threshold faces.
- A separate matches.csv for detections meeting the configured threshold.
- Blur, brightness, face-size, and detector-confidence measurements.
- A time-bucketed shortlist of the strongest below-threshold candidate frames.
- A ranked candidates_top.csv and scan_summary.json.

Quality measurements are descriptive diagnostics only. They do not establish
identity and are not used to alter the face-recognition similarity score.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOG = logging.getLogger("face-video-search")
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".mpeg", ".mpg"}

# Heavy dependencies are intentionally lazy-loaded so --help remains quick.
av = None
cv2 = None
np = None
ort = None
FaceAnalysis = None
YoutubeDL = None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Search a local or YouTube video for a target face. Save accepted "
            "matches, all detected-face scores, ranked uncertain candidates, "
            "quality diagnostics, timestamps, and a scan summary."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Path to a local video file")
    source.add_argument("--youtube-url", help="YouTube video URL; playlists are not expanded")

    parser.add_argument("--target", required=True, nargs="+", type=Path,
                        help="One or more reference photos of the SAME person")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Output folder")
    parser.add_argument("--max-height", type=int, default=720,
                        help="Maximum YouTube video height; 0 means no limit")
    parser.add_argument("--threshold", type=float, default=0.45,
                        help="Acceptance threshold for cosine similarity (default: 0.45)")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Analyze every Nth decoded frame; 1 analyzes every frame")
    parser.add_argument("--det-size", type=int, default=640,
                        help="InsightFace detector input size")
    parser.add_argument("--model", default="buffalo_l", help="InsightFace model pack name")
    parser.add_argument("--progress-every", "--log-every", type=int, default=30,
                        help="Print progress every N decoded frames (default: 30)")
    parser.add_argument("--image-interval", type=float, default=1.0,
                        help="Minimum seconds between accepted-match highlight images; 0 saves every matching frame")

    parser.add_argument("--max-candidate-images", type=int, default=50,
                        help="Maximum below-threshold candidate images to retain (default: 50)")
    parser.add_argument("--candidate-bin-seconds", type=float, default=1.0,
                        help="Keep at most the best below-threshold candidate per time bucket (default: 1 second)")
    parser.add_argument("--candidate-min-score", type=float, default=-1.0,
                        help="Minimum similarity for candidate-image ranking; CSV still records every face")
    parser.add_argument("--verbose", action="store_true", help="Show full diagnostic traceback on errors")

    args = parser.parse_args()
    if args.max_height < 0:
        parser.error("--max-height must be 0 or greater")
    if not -1.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between -1 and 1 for cosine similarity")
    if args.frame_stride < 1:
        parser.error("--frame-stride must be at least 1")
    if args.det_size < 160:
        parser.error("--det-size must be at least 160")
    if args.progress_every < 1:
        parser.error("--progress-every must be at least 1")
    if args.image_interval < 0:
        parser.error("--image-interval must be 0 or greater")
    if args.max_candidate_images < 0:
        parser.error("--max-candidate-images must be 0 or greater")
    if args.candidate_bin_seconds <= 0:
        parser.error("--candidate-bin-seconds must be greater than 0")
    if not -1.0 <= args.candidate_min_score <= 1.0:
        parser.error("--candidate-min-score must be between -1 and 1")
    return args


def configure_logging(verbose: bool = False):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_runtime_dependencies():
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
            "A required package is missing. Activate your .venv and run: "
            "python -m pip install -r requirements.txt"
        ) from exc
    av, cv2, np, ort = av_module, cv2_module, np_module, ort_module
    FaceAnalysis, YoutubeDL = FaceAnalysisClass, YoutubeDLClass


class YtDlpLogger:
    def debug(self, message):
        if not str(message).startswith("[debug]"):
            LOG.debug("yt-dlp: %s", message)

    def warning(self, message):
        LOG.warning("yt-dlp: %s", message)

    def error(self, message):
        LOG.error("yt-dlp: %s", message)


def download_youtube_video(url: str, output_dir: Path, max_height: int) -> Path:
    download_dir = output_dir / "downloads"
    download_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Source: YouTube URL")
    LOG.info("Download directory: %s", download_dir.resolve())
    LOG.info("Maximum requested video height: %s", f"{max_height}p" if max_height else "uncapped")

    if not shutil.which("deno"):
        LOG.warning("Deno not found on PATH. YouTube format access may be limited; macOS: brew install deno")
    if not shutil.which("ffmpeg"):
        LOG.warning("FFmpeg not found on PATH. macOS: brew install ffmpeg")

    fmt = f"bv*[height<={max_height}]/b[height<={max_height}]" if max_height else "bv*/b"
    options = {
        "format": fmt,
        "outtmpl": str(download_dir / "%(id)s_%(format_id)s.%(ext)s"),
        "noplaylist": True,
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
        "progress_hooks": [
            lambda d: LOG.info("Download finished: %s", d.get("filename")) if d.get("status") == "finished" else None
        ],
    }
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as exc:
        raise RuntimeError(
            "YouTube download failed. Check the URL, connection, yt-dlp version, "
            "and permission to access the video. HTTP 503/timeouts may be temporary."
        ) from exc

    if not info or not info.get("id"):
        raise RuntimeError("yt-dlp did not return a usable video ID")
    candidates = [p for p in download_dir.glob(f"{info['id']}_*")
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS]
    if not candidates:
        raise FileNotFoundError(f"No downloaded video found for ID {info['id']} in {download_dir}")
    video_path = max(candidates, key=lambda p: p.stat().st_mtime)
    LOG.info("YouTube video ready: %s", video_path.resolve())
    return video_path


def get_providers():
    available = ort.get_available_providers()
    if "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"], 0
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0
    return ["CPUExecutionProvider"], -1


def face_embedding(face):
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = getattr(face, "embedding", None)
    if emb is None:
        raise ValueError("Face has no recognition embedding")
    vector = np.asarray(emb, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm <= 0 or not math.isfinite(norm):
        raise ValueError("Invalid face embedding")
    return vector / norm


def face_box(face, frame_width: int, frame_height: int):
    x1, y1, x2, y2 = np.asarray(face.bbox, dtype=float).tolist()
    x1 = max(0, min(frame_width - 1, int(round(x1))))
    y1 = max(0, min(frame_height - 1, int(round(y1))))
    x2 = max(0, min(frame_width, int(round(x2))))
    y2 = max(0, min(frame_height, int(round(y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def face_quality_metrics(frame_bgr, face, box):
    """Return descriptive crop metrics; these do NOT change identity scores."""
    x1, y1, x2, y2 = box
    crop = frame_bgr[y1:y2, x1:x2]
    width, height = max(0, x2 - x1), max(0, y2 - y1)
    area = width * height
    det_score = getattr(face, "det_score", None)
    det_score = float(det_score) if det_score is not None else None

    if crop.size == 0:
        blur_variance = None
        brightness_mean = None
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else None
        brightness_mean = float(gray.mean()) if gray.size else None

    return {
        "detector_confidence": det_score,
        "face_width_px": width,
        "face_height_px": height,
        "face_area_px": area,
        "blur_variance": blur_variance,
        "brightness_mean": brightness_mean,
    }


def format_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def safe_time(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_-]", "-", value)


def timestamp_for_frame(frame, frame_index: int, fps: float | None) -> float:
    if frame.pts is not None and frame.time_base is not None:
        value = float(frame.pts * frame.time_base)
        if math.isfinite(value):
            return value
    if fps and fps > 0:
        return frame_index / fps
    raise RuntimeError("Could not determine frame presentation timestamp or FPS")


def estimate_frame_count(stream):
    try:
        if stream.frames and int(stream.frames) > 0:
            return int(stream.frames)
    except (TypeError, ValueError):
        pass
    try:
        duration = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else 0.0
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        if duration > 0 and fps > 0 and math.isfinite(duration) and math.isfinite(fps):
            return int(round(duration * fps))
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    return None


def draw_label(image, text: str, x: int, y: int, color):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    top = max(0, y - th - baseline - 8)
    right = min(image.shape[1] - 1, x + tw + 10)
    bottom = min(image.shape[0] - 1, y + baseline + 4)
    cv2.rectangle(image, (x, top), (right, bottom), color, -1)
    cv2.putText(image, text, (x + 5, max(th + 2, y - baseline)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 15, 15), 2, cv2.LINE_AA)


def annotate_matches(frame_bgr, matched_faces, timestamp: str):
    image = frame_bgr.copy()
    h, w = image.shape[:2]
    for face, score, _ref_index, _quality, box in matched_faces:
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2, y2), (40, 220, 70), 3)
        draw_label(image, f"ACCEPTED MATCH {score:.3f}", x1, y1, (40, 220, 70))
    cv2.putText(image, f"Timestamp: {timestamp}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def annotate_candidate(frame_bgr, score: float, timestamp: str, box, quality: dict):
    image = frame_bgr.copy()
    x1, y1, x2, y2 = box
    color = (0, 190, 255)  # orange/yellow: review candidate, not a confirmed match
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
    blur = quality.get("blur_variance")
    blur_text = f"blur={blur:.1f}" if blur is not None else "blur=n/a"
    draw_label(image, f"REVIEW CANDIDATE {score:.3f} | {blur_text}", x1, y1, color)
    cv2.putText(image, f"NOT VERIFIED | {timestamp}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def load_references(app, paths):
    refs = []
    for raw_path in paths:
        path = raw_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Reference image not found: {path}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read reference image: {path}")
        faces = app.get(image)
        if not faces:
            raise ValueError(f"No face detected in reference image: {path}")
        if len(faces) > 1:
            LOG.warning("%s contains %d faces. Using the largest face; crop to one person for better control.",
                        path.name, len(faces))
        selected = max(faces, key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0])) *
                       max(0.0, float(f.bbox[3] - f.bbox[1])))
        refs.append(face_embedding(selected))
        LOG.info("Loaded target reference: %s", path.name)
    return refs


def write_candidate_image(frame_bgr, candidate: dict, candidate_dir: Path, bucket: int):
    timestamp = candidate["timestamp"]
    filename = f"candidate_second_{bucket:08d}_t{safe_time(timestamp)}.jpg"
    path = candidate_dir / filename
    annotated = annotate_candidate(frame_bgr, candidate["similarity"], timestamp,
                                   candidate["bbox"], candidate["quality"])
    if not cv2.imwrite(str(path), annotated):
        raise OSError(f"Could not save candidate image: {path}")
    return path


def save_candidate_top_csv(selected_candidates: dict[int, dict], output_dir: Path):
    path = output_dir / "candidates_top.csv"
    columns = [
        "rank", "frame_number", "timestamp", "timestamp_seconds", "time_bucket_seconds",
        "face_index", "similarity", "best_reference_number", "detector_confidence",
        "face_width_px", "face_height_px", "face_area_px", "blur_variance", "brightness_mean",
        "x1", "y1", "x2", "y2", "candidate_image",
    ]
    ranked = sorted(selected_candidates.values(), key=lambda x: x["similarity"], reverse=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for rank, item in enumerate(ranked, start=1):
            quality = item["quality"]
            x1, y1, x2, y2 = item["bbox"]
            writer.writerow({
                "rank": rank,
                "frame_number": item["frame_number"],
                "timestamp": item["timestamp"],
                "timestamp_seconds": f"{item['timestamp_seconds']:.6f}",
                "time_bucket_seconds": item["time_bucket"],
                "face_index": item["face_index"],
                "similarity": f"{item['similarity']:.6f}",
                "best_reference_number": item["best_reference_number"],
                "detector_confidence": quality["detector_confidence"],
                "face_width_px": quality["face_width_px"],
                "face_height_px": quality["face_height_px"],
                "face_area_px": quality["face_area_px"],
                "blur_variance": quality["blur_variance"],
                "brightness_mean": quality["brightness_mean"],
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "candidate_image": str(item["image_path"].relative_to(output_dir)),
            })
    return path, len(ranked)


def run_search(args):
    args.output = args.output.expanduser().resolve()
    for target in args.target:
        if not target.expanduser().is_file():
            raise FileNotFoundError(f"Reference image not found: {target.expanduser().resolve()}")

    args.output.mkdir(parents=True, exist_ok=True)
    if args.youtube_url:
        video_path = download_youtube_video(args.youtube_url, args.output, args.max_height)
    else:
        video_path = args.video.expanduser().resolve()
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")
        LOG.info("Source: local video")

    highlight_dir = args.output / "highlighted_frames"
    candidate_dir = args.output / "candidate_frames"
    highlight_dir.mkdir(parents=True, exist_ok=True)
    candidate_dir.mkdir(parents=True, exist_ok=True)

    providers, ctx_id = get_providers()
    LOG.info("Initializing InsightFace model '%s' with providers: %s", args.model, ", ".join(providers))
    LOG.info("Reference photos supplied: %d", len(args.target))
    app = FaceAnalysis(name=args.model, providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=(args.det_size, args.det_size))
    references = load_references(app, args.target)

    matches_path = args.output / "matches.csv"
    candidates_path = args.output / "candidates.csv"
    summary_path = args.output / "scan_summary.json"

    match_columns = [
        "frame_number", "timestamp", "timestamp_seconds", "similarity", "best_reference_number",
        "face_index", "detector_confidence", "face_width_px", "face_height_px", "face_area_px",
        "blur_variance", "brightness_mean", "x1", "y1", "x2", "y2", "highlighted_image",
    ]
    candidate_columns = [
        "frame_number", "timestamp", "timestamp_seconds", "face_index", "similarity",
        "accepted_match", "best_reference_number", "detector_confidence", "face_width_px",
        "face_height_px", "face_area_px", "blur_variance", "brightness_mean",
        "x1", "y1", "x2", "y2",
    ]

    decoded_frames = analyzed_frames = frames_with_faces = frames_with_matches = 0
    total_faces_detected = accepted_match_rows = below_threshold_faces = 0
    match_images_saved = 0
    last_match_image_time = None
    first_source_timestamp = None
    best_similarity_overall = None
    best_below_threshold = None
    # For each one-second (or configured) time bucket, remember the best score.
    candidate_bucket_best: dict[int, float] = {}
    # Retain at most N candidate image files globally, one image per time bucket.
    selected_candidates: dict[int, dict] = {}

    started_wall = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    video_metadata: dict[str, Any] = {}

    LOG.info("Video: %s", video_path.resolve())
    LOG.info("Output folder: %s", args.output)
    LOG.info("Acceptance threshold: %.3f", args.threshold)
    LOG.info("Candidate image minimum score: %.3f", args.candidate_min_score)
    LOG.info("Maximum candidate images: %d | time bucket: %.2fs", args.max_candidate_images, args.candidate_bin_seconds)
    LOG.info("Frame stride: %d | progress interval: every %d decoded frames", args.frame_stride, args.progress_every)
    LOG.info("Quality metrics are diagnostic only; they do not change similarity scores.")

    with av.open(str(video_path)) as container:
        streams = [s for s in container.streams if s.type == "video"]
        if not streams:
            raise RuntimeError("No video stream found in input")
        stream = streams[0]
        estimated_frames = estimate_frame_count(stream)
        try:
            fps = float(stream.average_rate) if stream.average_rate else None
        except (TypeError, ValueError, ZeroDivisionError):
            fps = None
        try:
            duration = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else None
        except (TypeError, ValueError, ZeroDivisionError):
            duration = None
        video_metadata = {
            "estimated_frames": estimated_frames,
            "average_fps": fps,
            "duration_seconds": duration,
            "width": getattr(stream, "width", None),
            "height": getattr(stream, "height", None),
            "codec": getattr(stream.codec_context, "name", None),
        }
        LOG.info("Video metadata: %s", video_metadata)

        with matches_path.open("w", newline="", encoding="utf-8") as mf, \
             candidates_path.open("w", newline="", encoding="utf-8") as cf:
            match_writer = csv.DictWriter(mf, fieldnames=match_columns)
            candidate_writer = csv.DictWriter(cf, fieldnames=candidate_columns)
            match_writer.writeheader()
            candidate_writer.writeheader()
            mf.flush()
            cf.flush()

            for frame_index, video_frame in enumerate(container.decode(stream)):
                decoded_frames += 1
                frame_number = frame_index + 1
                analyze = (frame_index % args.frame_stride == 0)
                face_count = "n/a"
                matches_this_frame = 0
                seconds_abs = timestamp_for_frame(video_frame, frame_index, fps)
                if first_source_timestamp is None:
                    first_source_timestamp = seconds_abs
                seconds = max(0.0, seconds_abs - first_source_timestamp)
                stamp = format_timestamp(seconds)
                frame_best_similarity = None

                if analyze:
                    analyzed_frames += 1
                    frame_bgr = video_frame.to_ndarray(format="bgr24")
                    frame_h, frame_w = frame_bgr.shape[:2]
                    faces = app.get(frame_bgr)
                    face_count = len(faces)
                    if faces:
                        frames_with_faces += 1
                    matched_for_annotation = []
                    match_rows_for_frame = []

                    for face_index, face in enumerate(faces, start=1):
                        total_faces_detected += 1
                        try:
                            vector = face_embedding(face)
                            similarities = [float(np.dot(vector, ref)) for ref in references]
                            best_ref_index = int(np.argmax(similarities))
                            score = similarities[best_ref_index]
                        except (ValueError, TypeError, FloatingPointError) as exc:
                            LOG.debug("Skipping face without a usable embedding: %s", exc)
                            continue

                        frame_best_similarity = score if frame_best_similarity is None else max(frame_best_similarity, score)
                        best_similarity_overall = score if best_similarity_overall is None else max(best_similarity_overall, score)
                        box = face_box(face, frame_w, frame_h)
                        quality = face_quality_metrics(frame_bgr, face, box)
                        accepted = score >= args.threshold
                        x1, y1, x2, y2 = box

                        candidate_writer.writerow({
                            "frame_number": frame_number,
                            "timestamp": stamp,
                            "timestamp_seconds": f"{seconds:.6f}",
                            "face_index": face_index,
                            "similarity": f"{score:.6f}",
                            "accepted_match": accepted,
                            "best_reference_number": best_ref_index + 1,
                            "detector_confidence": quality["detector_confidence"],
                            "face_width_px": quality["face_width_px"],
                            "face_height_px": quality["face_height_px"],
                            "face_area_px": quality["face_area_px"],
                            "blur_variance": quality["blur_variance"],
                            "brightness_mean": quality["brightness_mean"],
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        })

                        if accepted:
                            matches_this_frame += 1
                            accepted_match_rows += 1
                            matched_for_annotation.append((face, score, best_ref_index + 1, quality, box))
                            match_rows_for_frame.append({
                                "frame_number": frame_number,
                                "timestamp": stamp,
                                "timestamp_seconds": f"{seconds:.6f}",
                                "similarity": f"{score:.6f}",
                                "best_reference_number": best_ref_index + 1,
                                "face_index": face_index,
                                "detector_confidence": quality["detector_confidence"],
                                "face_width_px": quality["face_width_px"],
                                "face_height_px": quality["face_height_px"],
                                "face_area_px": quality["face_area_px"],
                                "blur_variance": quality["blur_variance"],
                                "brightness_mean": quality["brightness_mean"],
                                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                "highlighted_image": "",
                            })
                        else:
                            below_threshold_faces += 1
                            if best_below_threshold is None or score > best_below_threshold:
                                best_below_threshold = score
                            if args.max_candidate_images > 0 and score >= args.candidate_min_score:
                                bucket = int(seconds // args.candidate_bin_seconds)
                                prev_best = candidate_bucket_best.get(bucket)
                                if prev_best is None or score > prev_best:
                                    candidate_bucket_best[bucket] = score
                                    current_min = min((x["similarity"] for x in selected_candidates.values()), default=None)
                                    bucket_already_selected = bucket in selected_candidates
                                    should_retain = (
                                        bucket_already_selected
                                        or len(selected_candidates) < args.max_candidate_images
                                        or current_min is None
                                        or score > current_min
                                    )
                                    if should_retain:
                                        if bucket_already_selected:
                                            old_path = selected_candidates[bucket]["image_path"]
                                            old_path.unlink(missing_ok=True)
                                        elif len(selected_candidates) >= args.max_candidate_images:
                                            worst_bucket = min(selected_candidates, key=lambda b: selected_candidates[b]["similarity"])
                                            worst = selected_candidates.pop(worst_bucket)
                                            worst["image_path"].unlink(missing_ok=True)

                                        candidate_info = {
                                            "frame_number": frame_number,
                                            "timestamp": stamp,
                                            "timestamp_seconds": seconds,
                                            "time_bucket": bucket,
                                            "face_index": face_index,
                                            "similarity": score,
                                            "best_reference_number": best_ref_index + 1,
                                            "quality": quality,
                                            "bbox": box,
                                        }
                                        image_path = write_candidate_image(frame_bgr, candidate_info, candidate_dir, bucket)
                                        candidate_info["image_path"] = image_path
                                        selected_candidates[bucket] = candidate_info

                    if matched_for_annotation:
                        frames_with_matches += 1
                        save_image = (
                            last_match_image_time is None
                            or args.image_interval == 0
                            or seconds - last_match_image_time >= args.image_interval
                        )
                        if save_image:
                            annotated = annotate_matches(frame_bgr, matched_for_annotation, stamp)
                            image_name = f"frame_{frame_number:08d}_t{safe_time(stamp)}.jpg"
                            image_path = highlight_dir / image_name
                            if not cv2.imwrite(str(image_path), annotated):
                                raise OSError(f"Could not save highlighted image: {image_path}")
                            last_match_image_time = seconds
                            match_images_saved += 1
                            relative_image_path = str(image_path.relative_to(args.output))
                            LOG.info("  -> HIGHLIGHT SAVED: %s", image_name)
                        else:
                            relative_image_path = ""

                        for row in match_rows_for_frame:
                            row["highlighted_image"] = relative_image_path
                            match_writer.writerow(row)

                    if analyzed_frames % 100 == 0:
                        mf.flush()
                        cf.flush()

                if decoded_frames % args.progress_every == 0 or decoded_frames == estimated_frames:
                    elapsed = max(time.monotonic() - started, 0.001)
                    speed = analyzed_frames / elapsed
                    total_label = f"{estimated_frames:,}" if estimated_frames else "?"
                    LOG.info(
                        "PROGRESS | frame %s/%s | %s | timestamp=%s | faces_detected=%s | "
                        "matches_this_frame=%d | total_faces=%d | accepted_match_rows=%d | "
                        "below_threshold_faces=%d | candidate_images=%d | best_similarity=%s | "
                        "elapsed=%.1fs | speed=%.2f analyzed-fps",
                        f"{decoded_frames:,}", total_label,
                        "ANALYZED" if analyze else "SKIPPED (frame stride)", stamp, face_count,
                        matches_this_frame, total_faces_detected, accepted_match_rows,
                        below_threshold_faces, len(selected_candidates),
                        f"{frame_best_similarity:.4f}" if frame_best_similarity is not None else "n/a",
                        elapsed, speed,
                    )
            mf.flush()
            cf.flush()

    top_csv_path, candidate_image_count = save_candidate_top_csv(selected_candidates, args.output)
    elapsed_total = max(time.monotonic() - started, 0.001)
    avg_speed = analyzed_frames / elapsed_total
    best_candidate_score = best_below_threshold
    summary = {
        "schema_version": "1.5",
        "started_at_utc": started_wall,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_type": "youtube" if args.youtube_url else "local_file",
        "source_video": str(video_path.resolve()),
        "output_directory": str(args.output.resolve()),
        "video": video_metadata,
        "configuration": {
            "model": args.model,
            "providers": providers,
            "threshold": args.threshold,
            "frame_stride": args.frame_stride,
            "detector_size": args.det_size,
            "candidate_min_score": args.candidate_min_score,
            "max_candidate_images": args.max_candidate_images,
            "candidate_bin_seconds": args.candidate_bin_seconds,
            "reference_image_count": len(args.target),
        },
        "results": {
            "decoded_frames": decoded_frames,
            "analyzed_frames": analyzed_frames,
            "frames_skipped_by_stride": decoded_frames - analyzed_frames,
            "frames_with_faces": frames_with_faces,
            "total_face_detections": total_faces_detected,
            "frames_with_accepted_matches": frames_with_matches,
            "accepted_match_rows": accepted_match_rows,
            "below_threshold_face_rows": below_threshold_faces,
            "highlighted_match_images_saved": match_images_saved,
            "candidate_images_saved": candidate_image_count,
            "best_similarity_any_face": best_similarity_overall,
            "best_below_threshold_candidate_similarity": best_candidate_score,
            "elapsed_seconds": round(elapsed_total, 3),
            "average_analyzed_fps": round(avg_speed, 3),
        },
        "files": {
            "matches_csv": str(matches_path.resolve()),
            "all_face_candidates_csv": str(candidates_path.resolve()),
            "ranked_candidates_csv": str(top_csv_path.resolve()),
            "highlighted_frames_directory": str(highlight_dir.resolve()),
            "candidate_frames_directory": str(candidate_dir.resolve()),
        },
        "interpretation_note": (
            "Similarity and image-quality measurements are model outputs/diagnostics, not proof of identity. "
            "Below-threshold candidate images are unverified and require human review. A missing candidate "
            "does not prove the person is absent from the video."
        ),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    LOG.info("=" * 72)
    LOG.info("SEARCH COMPLETE | v1.5 DIAGNOSTIC MODE")
    LOG.info("Decoded frames: %s", f"{decoded_frames:,}")
    LOG.info("Analyzed frames: %s", f"{analyzed_frames:,}")
    LOG.info("Frames with one or more detected faces: %s", f"{frames_with_faces:,}")
    LOG.info("Total face detections: %s", f"{total_faces_detected:,}")
    LOG.info("Accepted match rows: %s", f"{accepted_match_rows:,}")
    LOG.info("Below-threshold face rows: %s", f"{below_threshold_faces:,}")
    LOG.info("Highlighted match images saved: %s", f"{match_images_saved:,}")
    LOG.info("Ranked candidate images saved: %s", f"{candidate_image_count:,}")
    LOG.info("Best similarity observed: %s", f"{best_similarity_overall:.5f}" if best_similarity_overall is not None else "none")
    LOG.info("Elapsed time: %.1fs | Average analyzed speed: %.2f FPS", elapsed_total, avg_speed)
    LOG.info("Matches CSV: %s", matches_path.resolve())
    LOG.info("All detected-face scores: %s", candidates_path.resolve())
    LOG.info("Ranked candidates CSV: %s", top_csv_path.resolve())
    LOG.info("Summary JSON: %s", summary_path.resolve())
    LOG.info("Candidate images: %s", candidate_dir.resolve())
    LOG.info("Highlighted match images: %s", highlight_dir.resolve())
    if accepted_match_rows == 0:
        LOG.warning("No detections met the acceptance threshold. Inspect candidates.csv and candidate_frames; zero accepted matches does not prove absence.")
    return 0


def main():
    args = parse_args()
    configure_logging(args.verbose)
    try:
        load_runtime_dependencies()
        return run_search(args)
    except KeyboardInterrupt:
        LOG.warning("Interrupted by user. Partial CSVs/images may remain in the output folder.")
        return 130
    except Exception as exc:
        LOG.error("%s", exc)
        if args.verbose:
            LOG.exception("Full error details")
        return 1


if __name__ == "__main__":
    sys.exit(main())
