"""Check decoded pixels and source timestamps against the fixture PNGs."""
import itertools
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for clip, group in itertools.groupby(manifest, key=lambda row: row["clip"]):
        rows = list(group)
        video = str(root / f"{clip}.mkv")
        pts = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "frame=pts_time", "-of", "csv=p=0", video,
        ], text=True).splitlines()
        decoded = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", video, "-f", "rawvideo", "-pix_fmt", "gray",
            "-threads", "1", "-",
        ])
        if len(pts) != len(rows):
            raise ValueError(f"{clip}: wrong frame count")
        offset = 0
        for row, timestamp in zip(rows, pts):
            with Image.open(root / row["file"]) as image:
                expected = image.tobytes()
            if (round(float(timestamp) * 1000) != row["pts_ms"]
                    or decoded[offset:offset + len(expected)] != expected):
                raise ValueError(f"{row['frame_id']}: pixel or PTS mismatch")
            offset += len(expected)
        if offset != len(decoded):
            raise ValueError(f"{clip}: unexpected trailing decoded data")
    print(f"Verified pixels and source PTS for {len(manifest)} frames.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
