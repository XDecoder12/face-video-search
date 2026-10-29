# Face Video Search

**Phase 1: Local command-line prototype for face search in video**

Face Video Search accepts a local video file or a single YouTube video URL, looks for a person using one or more reference photos, and saves timestamped images when the configured face-similarity threshold is met. It also writes matching detections to a CSV file and prints detailed progress to the terminal.

> **Project status:** Early prototype. The current implementation is designed to validate the core video-to-frame-to-face-match workflow. It is not yet a production-ready, high-recall identity search platform, and it cannot guarantee recognition in every image quality or appearance condition.

Use only videos and reference photos that you are authorized to process. If using YouTube, comply with applicable law, the platform's terms, and any rights or permissions relevant to the content.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Current scope and limitations](#current-scope-and-limitations)
- [Requirements](#requirements)
- [Installation on macOS](#installation-on-macos)
- [Reference photo guidance](#reference-photo-guidance)
- [Run a search](#run-a-search)
- [Command-line options](#command-line-options)
- [Output files](#output-files)
- [Understanding the results](#understanding-the-results)
- [Performance notes](#performance-notes)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Privacy, responsible use, and model licensing](#privacy-responsible-use-and-model-licensing)
- [Contributing](#contributing)

## Features

- **Local video input:** process a video already on your computer.
- **YouTube URL input:** use `yt-dlp` to download one video before processing it. Playlists are not expanded.
- **Reference photos:** provide one or more JPG, JPEG, or PNG images of the same person.
- **Multiple faces per frame:** detect multiple faces in a frame and compare each detected face with the supplied target references.
- **Face embeddings:** use InsightFace to generate face representations and compare them using cosine similarity.
- **Highlighted snapshots:** save selected matching frames with a green bounding box, similarity score, and video-relative timestamp.
- **CSV output:** record each face detection that meets the configured threshold, including its timestamp, score, bounding box, and saved-image path where applicable.
- **Live terminal progress:** report decoded frames, analyzed frames, faces detected, matches, image count, elapsed time, and processing speed.
- **Video timestamps:** use decoded frame presentation timestamps where available, with an FPS fallback.
- **Configurable processing:** adjust the similarity threshold, detector input size, frame stride, snapshot interval, progress frequency, and YouTube download height.
- **Lazy startup:** `--help` displays CLI usage without initializing the video-processing and machine-learning stack.

## How it works

1. **Accept input.** Choose a local video (`--video`) or one YouTube URL (`--youtube-url`).
2. **Load reference images.** The app detects a face in each reference image and extracts an embedding. If a reference contains several faces, the largest detected face is used; for best results, crop each reference to one person.
3. **Prepare the recognition model.** InsightFace loads the selected model pack. The initial run may download model files.
4. **Decode video frames.** PyAV decodes the video. By default, every decoded frame is analyzed (`--frame-stride 1`).
5. **Detect and compare.** Each detected face is represented by an embedding and compared against all reference embeddings. The highest similarity is used for that face.
6. **Save qualifying results.** Faces whose similarity is at least the configured threshold are recorded in `matches.csv`. The program periodically saves highlighted images according to `--image-interval`.
7. **Print a summary.** At completion, the terminal reports frames processed, match rows, snapshots, elapsed time, and output paths.

## Current scope and limitations

The current program searches for **one target identity per run**. You may supply multiple reference photos, but those photos should all show the same person. The detector can find multiple faces in a frame, and each is checked against that one target identity.

The current implementation does **not** yet provide:

- a graphical user interface;
- a searchable registry or watchlist of multiple different identities in one run;
- persistent track IDs, face tracking, or merged appearance intervals;
- a ranked candidate report for below-threshold faces;
- automatic reference-photo repair or guaranteed recognition of extremely blurry, tiny, occluded, or turned-away faces;
- distributed processing, job queues, a database, authentication, or production monitoring.

A result of **zero matches does not prove the person is absent from the video**. It can mean the person is not present, that the detector did not find their face, that the face embedding was too different from the reference, or that the similarity threshold was too high. The current program records only matches that meet the threshold; below-threshold candidate ranking is a planned improvement.

No face-recognition system can guarantee identification in every image. When an image contains too little visual information, such as a face only a few pixels wide or completely obscured, the original identity information may not be recoverable. Thresholds should be validated on representative footage, with false matches and missed matches measured separately.

## Requirements

- **Python 3.10 or newer; Python 3.11 is recommended** for this project.
- `pip` and a virtual environment.
- Packages listed in [`requirements.txt`](requirements.txt): InsightFace, ONNX Runtime, OpenCV, PyAV, NumPy, and yt-dlp with its default extras.
- Internet access for package installation, first-time model download, and YouTube downloads.
- **Deno is recommended for YouTube extraction** with current yt-dlp versions.
- **FFmpeg is recommended** for video compatibility and for yt-dlp workflows that need stream merging or media conversion.

The script prefers the ONNX Runtime CoreML provider when available, then CUDA, and otherwise CPU. Actual acceleration depends on the installed runtime, hardware, and model support.

## Installation on macOS

The steps below assume the repository is in `~/Downloads/face_video_search_phase1`. Adjust the directory if yours is elsewhere.

### 1. Install system tools

Check your Python version:

```bash
python3 --version
```

With Homebrew, install Python 3.11 and the media tools:

```bash
brew install python@3.11 ffmpeg deno
```

Confirm that the commands are available:

```bash
python3.11 --version
echo "Deno: $(deno --version | head -n 1)"
ffmpeg -version
```

### 2. Create and activate a virtual environment

From the project directory:

```bash
cd ~/Downloads/face_video_search_phase1
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Use `python -m pip` rather than a bare `pip` command so packages are installed into the active Python environment.

### 3. Verify the installation

```bash
python --version
python -m pip --version
python -c "import insightface, av, cv2, yt_dlp; print('All imports OK')"
python -m py_compile face_video_search.py
python face_video_search.py --help
```

The help command should display CLI options without initializing InsightFace. The first actual search may download the selected InsightFace model pack and can therefore take longer than subsequent runs.

## Reference photo guidance

PNG and JPEG images are supported. Use clear, genuine photos where the person's face occupies a useful part of the image. Good lighting, visible facial features, and minimal motion blur generally help. A single-person crop is preferable to a group picture.

You can provide multiple reference photos of **the same person** to cover different conditions, such as glasses, facial hair, angles, or lighting. These references can improve coverage but do not guarantee a match in every condition.

Example project layout:

```text
face_video_search_phase1/
├── face_video_search.py
├── requirements.txt
├── README.md
├── target_face_1.png
├── target_face_2.png
└── .venv/
```

The reference photos do not have to live in the project directory if you pass valid paths to them. Keep personal reference photos out of GitHub and other shared repositories unless you explicitly intend to share them and have appropriate authorization.

## Run a search

Run these commands from the project directory with `.venv` activated.

### Search a local video

```bash
python face_video_search.py \
  --video './input_video.mp4' \
  --target './target_face.png' \
  --output './output'
```

### Use multiple reference photos of the same person

```bash
python face_video_search.py \
  --video './input_video.mp4' \
  --target './target_front.png' './target_glasses.png' './target_beard.png' \
  --output './output'
```

### Search a YouTube URL

```bash
python face_video_search.py \
  --youtube-url 'https://www.youtube.com/watch?v=VIDEO_ID' \
  --target './target_face.png' \
  --output './output' \
  --max-height 720
```

Replace `VIDEO_ID` with the actual URL of a video you are authorized to access and process. The downloader targets a maximum height of 720 pixels by default and downloads video only where possible because audio is not needed for frame analysis. Use `--max-height 480` for a smaller download, or `--max-height 0` to remove the height cap. The height cap applies only to YouTube downloads; it does not resize local videos.

YouTube extraction can fail because of network timeouts, HTTP 503 errors, access restrictions, or changes to the platform. The downloader retries several transient failures but cannot guarantee a successful download. It does not bypass access controls.

### Run a quick test

For a first test, prefer a short local clip where the target is known to be visible. This makes it easier to distinguish a detection or recognition problem from a case where the person may not appear at all.

For example, create a one-minute clip starting at 45 minutes using FFmpeg:

```bash
ffmpeg -ss 00:45:00 \
  -i './output/downloads/VIDEO_ID_FORMAT.mp4' \
  -t 00:01:00 \
  -c:v libx264 -preset ultrafast -crf 23 -an \
  './output/test_clip.mp4'
```

Replace the input filename and start time with your actual file and a useful timestamp. Then search the clip:

```bash
python face_video_search.py \
  --video './output/test_clip.mp4' \
  --target './target_face.png' \
  --output './output/test_results' \
  --progress-every 30
```

This quick test is optional. If you do not know whether a person appears in the source video, the program can still scan the full video; just be aware that no-match results are not proof of absence.

## Command-line options

Run `python face_video_search.py --help` for the installed script's options.

| Option | Default | Description |
|---|---:|---|
| `--video PATH` | None | Path to a local video. Mutually exclusive with `--youtube-url`. |
| `--youtube-url URL` | None | Download and analyze one YouTube video; playlists are not expanded. |
| `--target PATH [PATH ...]` | Required | One or more reference photos of the same person. |
| `--output PATH` | `./output` | Directory for downloads, CSV results, and highlighted images. |
| `--max-height N` | `720` | Maximum YouTube video height in pixels. Use `0` for no cap. Does not resize local videos. |
| `--threshold FLOAT` | `0.45` | Cosine-similarity cutoff from 0 to 1. This is an initial setting, not a universal accuracy boundary. |
| `--image-interval SECONDS` | `1.0` | Minimum time between saved highlight images while matches continue. Use `0` to save every matched frame. |
| `--frame-stride N` | `1` | Analyze every Nth decoded frame. `1` analyzes every frame; larger values are faster but may miss brief appearances. |
| `--det-size N` | `640` | Face detector input size. Larger values may help detect small faces but increase compute cost; test on your hardware. |
| `--model NAME` | `buffalo_l` | InsightFace model pack name. Review model terms before use. |
| `--progress-every N` | `1` | Print a progress line every N decoded frames. Use `30` or `100` to reduce log volume. |
| `--log-every N` | Alias | Alias for `--progress-every`. |
| `--verbose` | Off | Enable debug logging and print full error details. |

### Example: reduce terminal output on a long video

```bash
python face_video_search.py \
  --youtube-url 'https://www.youtube.com/watch?v=VIDEO_ID' \
  --target './target_face.png' \
  --output './output' \
  --max-height 720 \
  --frame-stride 1 \
  --progress-every 30
```

`--progress-every 30` changes how often progress is printed, not how many frames are analyzed. By contrast, `--frame-stride 30` analyzes only every 30th frame and can miss a short appearance.

## Output files

A typical output directory looks like this:

```text
output/
├── downloads/                       # created for YouTube URL input
│   └── VIDEO_ID_FORMAT.mp4
├── matches.csv
└── highlighted_frames/
    ├── frame_00000124_t00-00-04-100.jpg
    └── ...
```

### `matches.csv`

The CSV has one row per face detection that meets the similarity threshold in an analyzed frame. Current columns:

| Column | Meaning |
|---|---|
| `frame_number` | 1-based decoded frame number in the input video. |
| `timestamp` | Video-relative timestamp formatted as `HH:MM:SS.mmm`. |
| `timestamp_seconds` | Timestamp in seconds. |
| `similarity` | Cosine similarity between the detected face and its best reference embedding. |
| `x1`, `y1`, `x2`, `y2` | Bounding-box coordinates in the source frame. |
| `highlighted_image` | Relative path to a saved highlighted image, or blank if the image save interval did not trigger for that row. |

The timestamp is based on frame presentation timestamps when available, with an FPS fallback. The current code normalizes the first decoded frame to time zero, so timestamps are relative to the beginning of the processed file.

### `highlighted_frames/`

Images are saved as JPEGs. Each saved image highlights every target-threshold match found in that frame with a green box and a similarity score. The video-relative timestamp is drawn on the image.

The snapshot interval limits how often images are saved. The CSV may therefore have more rows than there are highlighted images. A CSV row with a blank `highlighted_image` does not mean that its match row was discarded; it means no new snapshot was saved for that row.

## Understanding the results

- **A match row is not a unique person or appearance.** The same person may produce many rows across consecutive frames.
- **A threshold is a trade-off.** Lowering `--threshold` may recover more true matches but also admit more false matches. Do not treat a score as proof of identity.
- **Zero matches is inconclusive.** The person may be absent, undetected, too blurry, too small, occluded, or below the selected similarity threshold.
- **The current script does not export below-threshold candidates.** Candidate ranking and review are planned improvements. If the full scan returns zero matches, first validate the pipeline on a short clip where the person is known to appear before changing the threshold for the entire source.
- **Frame sampling affects recall.** A higher `--frame-stride` can reduce runtime but may skip the only frame where a person is visible. For exhaustive temporal coverage, keep it at `1`.

## Performance notes

A long or high-frame-rate video can take hours to process on a laptop. Actual throughput depends on video dimensions, the number and size of faces, decoder speed, model, runtime provider, and hardware. The program prints elapsed time and measured analyzed frames per second so performance can be observed while it runs.

Suggestions:

1. Validate with a short clip before processing a multi-hour video.
2. Use a 720p or 480p YouTube download for initial experiments where that resolution is sufficient.
3. Set `--progress-every 30` or higher to reduce terminal output without skipping any frames.
4. Use `--frame-stride N` only when you consciously accept the risk of missing brief appearances.
5. Do not repeatedly run the entire long video just to tune a threshold; use representative test clips and maintain a validation set.

The current program is sequential and local. It has no job queue, database, distributed workers, or resumable frame-analysis checkpointing.

## Troubleshooting

### `python: command not found` or `pip: command not found`

On macOS, use `python3` to create the environment, activate `.venv`, and then use `python -m pip`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### `No matching distribution found for insightface>=2.0.0`

Confirm that the active virtual environment uses Python 3.10 or newer (Python 3.11 is recommended), then recreate the environment with that interpreter if necessary. Upgrading `pip` alone does not upgrade Python.

### YouTube warning about no JavaScript runtime

Install Deno and update yt-dlp inside the active environment:

```bash
brew install deno
python -m pip install --upgrade 'yt-dlp[default]'
deno --version
```

Current yt-dlp uses a supported JavaScript runtime for some YouTube extraction challenges. Refer to the [yt-dlp EJS setup guide](https://github.com/yt-dlp/yt-dlp/wiki/EJS) if the warning persists.

### YouTube HTTP 503 errors or timeouts

These are typically download or access failures, not face-recognition errors. Retry later, check the connection, update yt-dlp, and ensure that the video is available to your account and region. The downloader retries some failures, but retries cannot fix a persistent server or access problem.

### macOS duplicate `AVFFrameReceiver` or `AVFAudioReceiver` warnings

OpenCV and PyAV may bundle different FFmpeg-related libraries that register the same macOS Objective-C class names. A warning does not necessarily mean the import failed, but it should not be ignored if the process crashes or produces decoding problems. Preserve the full error and package versions when troubleshooting; do not randomly uninstall packages from the working environment.

### Search completed with zero matches

This means no face scored at or above the configured threshold in the frames analyzed. It does **not** establish that the person is absent. Check the target image, test a short clip where the person is known to appear, confirm that faces are being detected in the video, and tune the threshold using known positive and negative examples. Do not simply lower the threshold without reviewing the resulting false positives.

### No face found in a reference image

Use a photo with a larger, clearer face and less obstruction. If the input contains multiple people, crop it so only the intended person is present.

### Program interrupted

Pressing `Control + C` stops the process. A partial CSV or some images may already have been written; they should not be treated as a complete scan. Rerunning the current script starts the analysis again and is not a resumable job.

## Roadmap

### Phase 1 — command-line prototype (current)

- Local or YouTube video input.
- One target identity per run, with optional multiple references for that same identity.
- Per-frame face detection and embedding comparison.
- Timestamped highlighted images, CSV records, and terminal progress.

### Phase 1.5 — higher-recall diagnostics (planned)

- Candidate-score reporting below the normal acceptance threshold.
- Scan summary with counts for frames, faces, and detection outcomes.
- Candidate-frame review and diagnostics to distinguish detection failure from matching failure.
- Benchmarking on representative footage with measured precision and recall.

### Phase 2 — graphical interface (planned)

- Video upload or authorized URL input.
- Reference-photo selection.
- Search progress and cancellation controls.
- Timestamped result gallery and preview.

### Phase 3 — multi-person and temporal results (planned)

- Multiple target identities in a registry.
- Track IDs, repeated-detection deduplication, and approximate appearance intervals.
- Human review for uncertain candidates.

### Phase 4 — scalable processing (planned)

- Job queue, worker processes, GPU scheduling, storage and database layer.
- Retry and failure handling, access control, audit trails, and retention policies.

### Phase 5 — model and robustness evaluation (planned)

- Evaluate alternative detectors and recognition models on difficult footage.
- Test blur, low resolution, pose, lighting, occlusion, glasses, facial-hair changes, and age differences.
- Assess enhancement or super-resolution carefully; generated detail must not be treated as ground-truth evidence.
- Select operating thresholds based on measured false-match and missed-match rates.

## Privacy, responsible use, and model licensing

Face embeddings and reference images are sensitive personal data. Process only content you are authorized to use, keep reference photos and generated data secure, restrict access, and define a deletion/retention policy before deploying this system for other users. The prototype runs locally, but local processing does not remove your responsibility to handle personal data appropriately.

**Model licensing is separate from code licensing.** InsightFace states that its library code is MIT-licensed, while pretrained model packs distributed through its model zoo are for non-commercial research unless separately licensed. The default `buffalo_l` model should not be assumed suitable for commercial deployment. Review the latest [InsightFace model-zoo licensing guidance](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) and obtain appropriate authorization before commercial use. Third-party packages and downloaded media have their own terms as well.

This repository does not yet include a project-level `LICENSE` file. Unless a license is added, do not assume the project's source code is available for unrestricted reuse simply because it is hosted on GitHub.

## Contributing

Contributions and issue reports are welcome. Useful contributions include reproducible bug reports, test videos that you have the right to share, robust timestamp handling, performance profiling, candidate diagnostics, and documentation fixes.

Before opening a pull request:

1. Run `python -m py_compile face_video_search.py`.
2. Run `python face_video_search.py --help`.
3. Test changes on a short local video and document the environment used.
4. Do not commit target face photos, downloaded videos, generated output, model weights, credentials, or `.venv/`.

When reporting a bug, include the operating system, Python version, relevant package versions, command used (with private URLs or personal paths redacted), and the final error lines. Do not upload personal biometric data or copyrighted video unless you have permission to share it.
