"""Vision tool: what a viewer actually sees in an image or video, once per file."""
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

SYSTEM = """You inspect one advertising asset for a media-buying audit. Report only what is visible.
Return JSON: {"summary": str, "on_screen_text": [{"at": "mm:ss or image", "text": str}],
"elements": [{"at": "mm:ss or image", "region": "where in frame", "detail": str}],
"opening": str, "addresses_or_store_names": [str], "product_presentation": str}
For an image, note the vertical position of key elements as a percentage of height (0 = top),
so that a crop instruction can be checked."""


class Inspector:
    def __init__(self, store, llm):
        self.store, self.llm, self.memo = store, llm, {}
        self._lock = threading.Lock()

    def inspect(self, ad_id):
        ad = self.store.ads.get(ad_id)
        if not ad or not ad["media_path"]:
            return {"note": "text-only ad, no media"}
        path = self.store.root / ad["media_path"]
        # Carousel assets share a stem with -01, -02 suffixes.
        files = [path] if path.is_file() else sorted(path.parent.glob(path.stem + "*"))
        with self._lock:
            if ad["media_path"] in self.memo:
                return self.memo[ad["media_path"]]
        if not files:
            return {"note": "media file missing"}
        with tempfile.TemporaryDirectory() as tmp:
            images = []
            for f in files:
                if f.suffix.lower() == ".mp4":
                    images += frames(f, Path(tmp))
                else:
                    images.append((f"image {f.name}", f))
            if not images:
                return {"note": "video could not be decoded; install ffmpeg"}
            result = self.llm.json(SYSTEM, "Inspect this ad asset. Frame labels are timestamps in the original video.",
                                   images[:20], stage="vision", case_id=ad_id, max_tokens=2000)
        with self._lock:
            self.memo[ad["media_path"]] = result
        return result


def frames(video, out, limit=14):
    """Dense at the opening, then evenly spaced."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return []
    length = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                            "-of", "csv=p=0", str(video)]).strip())
    times = [t for t in (0, 1, 2, 3) if t < length]
    step = max(1.0, (length - 4) / (limit - len(times)))
    t = 4.0
    while t < length and len(times) < limit:
        times.append(t)
        t += step
    result = []
    for i, t in enumerate(times):
        target = out / f"{video.stem}_{i:02d}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                        "-vf", "scale='min(640,iw)':-2", str(target)], check=False)
        if target.exists():
            result.append((f"frame at {int(t) // 60:02d}:{int(t) % 60:02d} of {video.name}", target))
    return result
