"""Install the pinned Video Depth Anything Small source and checkpoint."""
import hashlib
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "models" / "Video-Depth-Anything"
WEIGHTS = ROOT / "models" / "video_depth_anything_vits.pth"
REVISION = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
SHA256 = "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609"
REPO = "https://github.com/DepthAnything/Video-Depth-Anything.git"
URL = ("https://huggingface.co/depth-anything/Video-Depth-Anything-Small/"
       "resolve/main/video_depth_anything_vits.pth?download=true")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_ready():
    revision = SOURCE / "REVISION"
    return (revision.is_file() and revision.read_text().strip() == REVISION
            and (SOURCE / "video_depth_anything/video_depth.py").is_file()
            and (SOURCE / "utils/util.py").is_file())


def install_source():
    with tempfile.TemporaryDirectory(dir=SOURCE.parent) as tmp:
        repo = Path(tmp) / "repo"
        code = Path(tmp) / "code"
        code.mkdir()
        subprocess.run(["git", "init", "-q", repo], check=True)
        git = ["git", "-C", str(repo)]
        subprocess.run([*git, "fetch", "--depth=1", REPO, REVISION], check=True)
        subprocess.run([
            *git, f"--work-tree={code}", "checkout", "-q", REVISION, "--",
            "LICENSE", "video_depth_anything", "utils/util.py",
        ], check=True)
        (code / "REVISION").write_text(REVISION + "\n")
        code.rename(SOURCE)


def main():
    SOURCE.parent.mkdir(exist_ok=True)
    if not SOURCE.exists():
        install_source()
    if not source_ready():
        raise RuntimeError(f"Move the incomplete or outdated folder {SOURCE} aside and rerun setup.")
    if not WEIGHTS.is_file() or digest(WEIGHTS) != SHA256:
        with tempfile.TemporaryDirectory(dir=WEIGHTS.parent) as tmp:
            download = Path(tmp) / WEIGHTS.name
            subprocess.run(["curl", "-fL", "--retry", "3", URL, "-o", download], check=True)
            if digest(download) != SHA256:
                raise RuntimeError("Model checksum mismatch. Check your download.")
            download.replace(WEIGHTS)
    print("Video Depth Anything Small is ready.")


if __name__ == "__main__":
    main()
