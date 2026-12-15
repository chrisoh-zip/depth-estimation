# Video depth estimation

[Video Depth Anything Small](https://github.com/DepthAnything/Video-Depth-Anything) estimates relative depth. OpenCV displays nearby objects in red and distant objects in blue.

## Setup

Use Python 3.12, Git and curl on a macOS or Linux desktop. Setup downloads the model and verifies its [weights](https://huggingface.co/depth-anything/Video-Depth-Anything-Small).

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python setup_model.py
```

## Run

```sh
.venv/bin/python depth_estimation.py "/path/to/your/video.mp4"
```

Supply your own video or omit the path to use `media/IMG_4806.MOV` if present. Inference runs locally and caches predictions in `.cache/` for replay.

**Space** pauses or resumes, **R** restarts, and **Q** or **Esc** quits.

Use `--once` to play once, `--size 308` to reduce memory use, or `--help` for all options.

## Tests

```sh
.venv/bin/python -m unittest discover -s tests
```
