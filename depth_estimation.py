"""Play a video as a color depth map."""
import argparse
import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

from setup_model import ROOT, SHA256, SOURCE, WEIGHTS, digest, source_ready

DEFAULT_CLIP = ROOT / "media" / "IMG_4806.MOV"
CACHE = ROOT / ".cache"
WINDOW = "Depth estimation"


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = cap.get(cv2.CAP_PROP_FPS)
        ok, first = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read the video or its frame rate: {path}")
        return first, fps
    finally:
        cap.release()


def _attention(layer, x):
    """Batch frames to limit peak memory."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    batch, tokens, channels = x.shape
    qkv = layer.qkv(x).reshape(batch, tokens, 3, layer.num_heads, -1)
    q, k, v = qkv.permute(2, 0, 3, 1, 4)
    chunks = zip(q.split(4), k.split(4), v.split(4))
    out = torch.cat([scaled_dot_product_attention(*chunk) for chunk in chunks])
    return layer.proj(out.transpose(1, 2).reshape(batch, tokens, channels))


def predict(frames, fps, size, device):
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.55")
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.45")
    import torch

    sys.path.insert(0, str(SOURCE))
    from video_depth_anything.video_depth import VideoDepthAnything

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    print(f"Estimating {len(frames)} frames on {device} with Video Depth Anything Small", flush=True)
    model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    if device in ("mps", "cpu"):
        for block in model.pretrained.blocks:
            attention = block.get_submodule("attn")
            attention.forward = _attention.__get__(attention)
    model.eval().to(device)
    with torch.inference_mode():
        maps, _ = model.infer_video_depth(frames, fps, input_size=size, device=device, fp32=True)
    if not np.isfinite(maps).all() or np.max(maps) > np.finfo(np.float16).max:
        raise ValueError("Invalid depth predictions. Try --device cpu.")
    return maps


def estimate(source, shape, fps, size, device, folder):
    import imageio_ffmpeg

    scale = size / min(shape)
    h, w = (2 * round(dim * scale / 2) for dim in shape)
    rgb = folder / "input.rgb"
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(source),
        "-map", "0:v:0", "-vf", f"scale={w}:{h}:flags=area", "-pix_fmt", "rgb24",
        "-fps_mode", "passthrough", "-f", "rawvideo", str(rgb),
    ], check=True)
    frames = np.memmap(rgb, mode="r", dtype=np.uint8).reshape(-1, h, w, 3)
    maps = predict(frames, fps, size, device)
    np.save(folder / "maps.npy", maps.astype(np.float16))


def get_key(delay):
    key = cv2.waitKey(max(1, delay)) & 255
    try:
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return 27
    except cv2.error:
        return 27
    return 27 if key in (ord("q"), ord("Q")) else key


def cache_path(source, size):
    key = f"{digest(source)}:{size}:{SHA256}"
    return CACHE / (hashlib.sha256(key.encode()).hexdigest()[:20] + ".npy")


def prepare(args, first, fps, preview, cache):
    if not source_ready() or not WEIGHTS.is_file() or digest(WEIGHTS) != SHA256:
        raise RuntimeError("Run python setup_model.py to install the verified model.")

    # A worker keeps the window responsive during inference.
    CACHE.mkdir(exist_ok=True)
    backdrop = cv2.convertScaleAbs(cv2.resize(first, preview), alpha=0.36)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        folder = Path(tmp)
        worker = multiprocessing.get_context("spawn").Process(
            target=estimate, args=(args.source, first.shape[:2], fps, args.size, args.device, folder)
        )
        worker.start()
        start = time.monotonic()
        try:
            while worker.is_alive():
                elapsed = int(time.monotonic() - start)
                frame = backdrop.copy()
                cv2.putText(frame, f"Estimating depth   {elapsed}s", (16, len(frame) // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, min(.85, preview[0] / 440),
                            (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, frame)
                if get_key(80) == 27:
                    return False
        finally:
            if worker.is_alive():
                worker.terminate()
            worker.join()
        if worker.exitcode:
            raise RuntimeError("Depth estimation failed. See the terminal output above.")
        (folder / "maps.npy").replace(cache)
    return True


def palette():
    stops = [
        (0.00, (8, 9, 49)), (0.13, (44, 44, 202)), (0.26, (0, 139, 255)),
        (0.43, (9, 237, 211)), (0.56, (136, 249, 119)), (0.70, (255, 224, 58)),
        (0.84, (255, 109, 24)), (0.95, (244, 34, 30)), (1.00, (204, 8, 45)),
    ]
    x, rgb = zip(*stops)
    channels = [np.interp(np.linspace(0, 1, 256), x, c) for c in zip(*rgb)]
    return np.stack(channels[::-1], axis=1).round().astype(np.uint8).reshape(256, 1, 3)


class DepthMap:
    colors = palette()

    def __init__(self, maps):
        self.maps = maps
        # Share contrast across frames to reduce flicker.
        sample = maps[::5, ::6, ::6].astype(np.float32)
        low, high = np.percentile(sample, [0.25, 99.75])
        self.span = max(float(high - low), 1e-6)
        floor = np.percentile(maps[:, ::10, ::10].astype(np.float32), 1, axis=(1, 2))
        self.floor = np.clip(floor, low, low + .01 * self.span)

    def frame(self, index, size):
        depth = self.maps[index].astype(np.float32)
        near = np.clip((depth - float(self.floor[index])) / self.span, 0, 1)
        gray = np.rint(255 * near ** 0.4).astype(np.uint8)
        color = cv2.applyColorMap(gray, self.colors)
        return cv2.resize(color, size, interpolation=cv2.INTER_CUBIC)


def play(maps, fps, preview, once):
    depth = DepthMap(maps)
    index, paused = 0, False
    deadline = time.monotonic()
    print("Space pause   R restart   Q / Esc quit", flush=True)
    while True:
        if not paused:
            cv2.imshow(WINDOW, depth.frame(index, preview))
            deadline += 1 / fps
        key = get_key(30 if paused else round((deadline - time.monotonic()) * 1000))
        if key == 27:
            return
        if key in (ord("r"), ord("R")):
            index, paused, deadline = 0, False, time.monotonic()
            continue
        if key == 32:
            paused = not paused
            deadline = time.monotonic()
        if paused:
            continue
        skipped = max(0, int((time.monotonic() - deadline) * fps))
        index += 1 + skipped
        deadline += skipped / fps
        if index >= len(maps):
            if once:
                return
            index = 0
            deadline = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("input", type=Path, nargs="?", help="Video to play")
    source.add_argument("--source", type=Path, help="Video to play instead of IMG_4806.MOV")
    parser.add_argument("--height", type=int, default=900, help="Maximum window height in pixels")
    parser.add_argument("--once", action="store_true", help="Close after one pass")
    parser.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    parser.add_argument("--size", type=int, choices=[252, 308, 392, 448], default=392)
    args = parser.parse_args()
    args.source = (args.source or args.input or DEFAULT_CLIP).expanduser().resolve()
    if not args.source.is_file():
        parser.error(f"Video not found: {args.source}. Use --source to select a file.")
    if args.height < 240:
        parser.error("Choose a height of at least 240 pixels.")

    cv2.setNumThreads(4)
    try:
        first, fps = read_clip(args.source)
        h, w = first.shape[:2]
        scale = min(1, args.height / h, 1.6 * args.height / w)
        preview = max(1, round(w * scale)), max(1, round(h * scale))
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cache = cache_path(args.source, args.size)
        if cache.is_file() or prepare(args, first, fps, preview, cache):
            play(np.load(cache, mmap_mode="r"), fps, preview, args.once)
    except KeyboardInterrupt:
        pass
    except (cv2.error, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
