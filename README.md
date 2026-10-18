# Face Video Search, Phase 1

A local command-line prototype that searches either a local video file or one YouTube video URL for a target face. It highlights matches, puts timestamps on saved images, writes per-frame match records to CSV, and reports detailed progress in the terminal.

Use only video and reference photos you have permission to analyze. For YouTube, only process or download videos where you have the right or permission to do so and follow the platform's applicable terms.

## What it does

- Accepts a local video (`--video`) or a YouTube URL (`--youtube-url`).
- Accepts one or multiple reference photos of the same person.
- Detects all faces in each analyzed frame and compares each face with the reference embeddings.
- Draws a green bounding box and similarity score around each matching face in saved snapshots.
- Adds the source-video timestamp to each snapshot.
- Writes `matches.csv`, with one row per matched face per analyzed frame.
- By default, prints detailed progress for every decoded frame, including decoded/analyzed counts, frame timestamp, faces detected, matches in the current frame, cumulative match rows, snapshot count, elapsed time and analyzed FPS.
- Uses the frame presentation timestamp when available, which is preferable to assuming a constant frame rate.
- Prefers the Apple CoreML execution provider when installed/available on macOS, then CUDA, then CPU.

A "match row" means one matched face in one analyzed frame, not one unique person or one continuous appearance. Appearance intervals and track IDs are planned for later phases.

## Requirements

- **Python 3.10 or newer. Python 3.11 is recommended.** InsightFace 2.x requires Python 3.10+.
- macOS terminal (zsh is fine).
- FFmpeg is recommended and is required by yt-dlp when separate YouTube video/audio streams need merging.
- An internet connection for pip installs, YouTube downloads, and first-time model download.

## macOS setup

First check Python versions installed:

```bash
python3 --version
python3 -m pip --version
```

If `python3` is older than 3.10, install a current Python. With Homebrew:

```bash
brew install python@3.11 ffmpeg
```

If Homebrew's `python3.11` command is not found after installation, close/reopen Terminal and check `python3.11 --version`. You can also install Python 3.11 from python.org.

From the project folder, remove the old virtual environment (only the `.venv` folder), then recreate it using Python 3.11:

```bash
deactivate 2>/dev/null || true
rm -rf .venv
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Use `python -m pip` rather than the standalone `pip` command. This makes sure packages install into the Python interpreter associated with the active virtual environment.

Verify the environment:

```bash
python --version
python -m pip --version
python -c "import insightface, av, cv2, yt_dlp; print('Imports OK')"
```

**Why the earlier install failed:** the earlier dependency line asked for `insightface>=2.0.0`, but pip showed versions only up to `1.0.1`. The likely cause is that the virtual environment uses a Python version below 3.10, so pip filters out newer incompatible releases. Updating pip alone does not upgrade the Python interpreter. Recreate `.venv` with Python 3.11 as shown above.

## Run with a local video

```bash
python face_video_search.py \
  --video ./input_video.mp4 \
  --target ./target_face.jpg \
  --output ./output
```

With several reference photos of the same person (for example, different lighting, glasses, facial hair or angles):

```bash
python face_video_search.py \
  --video ./input_video.mp4 \
  --target ./target_front.jpg ./target_glasses.jpg ./target_beard.jpg \
  --output ./output
```

## Run directly from a YouTube URL

```bash
python face_video_search.py \
  --youtube-url 'https://www.youtube.com/watch?v=VIDEO_ID' \
  --target ./target_face.jpg \
  --output ./output
```

The program uses yt-dlp to download one video (not an entire playlist) into `output/downloads/`, then searches the downloaded file. If download or stream merging fails, update yt-dlp and confirm FFmpeg is installed:

```bash
python -m pip install --upgrade 'yt-dlp[default]'
ffmpeg -version
```

On macOS with Homebrew, install FFmpeg using `brew install ffmpeg`. Some videos may be unavailable due to access restrictions or platform changes; this prototype does not bypass access controls.

## Useful options

```bash
python face_video_search.py \
  --youtube-url 'https://www.youtube.com/watch?v=VIDEO_ID' \
  --target ./target_face.jpg \
  --output ./output \
  --threshold 0.45 \
  --image-interval 1.0 \
  --frame-stride 1 \
  --progress-every 1
```

- `--threshold 0.45`: initial cosine similarity threshold, not a universal setting. Validate it on sample footage and tune for false matches versus missed matches.
- `--image-interval 1.0`: saves at most one snapshot per interval while matches continue. CSV rows still record every matching face in each analyzed frame.
- `--image-interval 0`: saves every matching frame. This can create very many images.
- `--frame-stride 1`: analyzes every frame. A higher value is faster but can miss brief appearances.
- `--progress-every 1`: prints a progress line for every decoded frame. Use `--progress-every 30` for a shorter terminal log on long videos. `--log-every` is retained as an alias.
- `--det-size 640`: detection model input size. Higher values may help with small faces but cost more processing time.
- `--verbose`: include debug logs.

## Output layout

```text
output/
├── downloads/                 # created when --youtube-url is used
│   └── VIDEO_ID.mp4
├── matches.csv
└── highlighted_frames/
    ├── frame_00000124_t00-00-04-100.jpg
    └── ...
```

The CSV includes frame number, timestamp (`HH:MM:SS.mmm`), timestamp in seconds, similarity score, bounding-box coordinates and an image path when a snapshot was saved for that frame. The terminal summary prints decoded frames, analyzed frames, skipped frames, match rows, number of images, elapsed time, output paths and average analyzed FPS.

If a match occurs during the snapshot interval but no new image is saved, the CSV row's `highlighted_image` field is blank. A future phase can map every CSV row to the nearest saved snapshot or export short video clips.

## What this prototype does not promise

- It cannot guarantee recognition in every blurry, low-resolution, occluded, turned-away, low-light, glasses or facial-hair-change case.
- Multiple reference photos may help cover appearance differences but do not eliminate false matches or missed matches.
- The threshold must be evaluated on representative footage. Similarity is probabilistic, not proof of identity.
- It can detect multiple faces in each frame but searches for one target identity per run. A multi-person watchlist, stable track IDs, continuous appearance intervals and a UI remain later phases.
- For unusual variable-frame-rate video containers, validate timestamps against the source video before relying on them in a production workflow.
- This is a local CLI prototype, not a scalable service. There is no job queue, database, authentication, distributed processing, audit trail or retention policy yet.

## Roadmap

1. **Phase 1:** local/YouTube source, one target identity, detailed terminal progress, CSV, highlighted timestamped snapshots.
2. **Phase 2:** GUI, upload/paste URL form, progress display, thumbnail gallery and clickable timestamps.
3. **Phase 3:** multiple registered people, track IDs, appearance intervals, deduplication and review tooling.
4. **Phase 4:** worker queue, GPU scheduling, persistent jobs/results, retries, access controls, audit logs and privacy-aware retention.
5. **Phase 5:** test and measure precision/recall across blur, lighting, pose, occlusion and appearance changes; tune operating thresholds.

## Model licensing note

The InsightFace library code is MIT-licensed, but its commonly used pretrained model packs (including `buffalo_l`) have separate terms and are marked for non-commercial research unless separately licensed. Review the current [InsightFace model usage and license notes](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) before commercial deployment.
