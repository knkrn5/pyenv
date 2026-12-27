import subprocess
import sys
from pathlib import Path
from faster_whisper import WhisperModel

def ts(t):
    ms = int(t * 1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"

videos = [Path(p) for p in sys.argv[1:]]
if not videos:
    sys.exit("Usage: uv run auto.py <video> [more videos]")
for v in videos:
    if not v.is_file():
        sys.exit(f"File not found: {v}")

model = WhisperModel("small.en", device="cpu", compute_type="int8")

for video in videos:
    audio_dir = video.parent / "audio"
    audio_dir.mkdir(exist_ok=True)
    audio = audio_dir / f"{video.stem}.m4a"
    srt = audio_dir / f"{video.stem}.srt"
    if srt.exists():
        print("Skipping, already done:", srt)
        continue

    if not audio.exists():
        tmp = audio_dir / f"{video.stem}.part.m4a"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video),
                        "-map", "0:a:0", "-vn", "-c:a", "copy", str(tmp)], check=True)
        tmp.rename(audio)

    print("Transcribing:", video.name)
    segments, _ = model.transcribe(str(audio), vad_filter=True)
    part = audio_dir / f"{video.stem}.srt.part"
    with part.open("w", encoding="utf-8") as f:
        for i, s in enumerate(segments, 1):
            f.write(f"{i}\n{ts(s.start)} --> {ts(s.end)}\n{s.text.strip()}\n\n")
            print(ts(s.end), s.text.strip(), flush=True)
    part.rename(srt)
    print("Saved:", srt)