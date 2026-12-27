import os
import sys
from faster_whisper import WhisperModel

def ts(t):
    ms = int(t * 1000)
    return f"{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}"

# if len(sys.argv) != 2:
#     sys.exit("Usage: python subs.py <video or audio file>")

# src = sys.argv[1]
src = "/home/karan/Videos/Marvels The Punisher 2017 Season 1 Complete 720p WEBRip x264 [i_c]/audio/Marvel's The Punisher S01E10 Virtue of the Vicious.wav"
out = os.path.splitext(src)[0] + ".srt"

if os.path.exists(out):
    sys.exit(f"Already exists, not overwriting: {out}")

model = WhisperModel("small.en", device="cpu", compute_type="int8")
segments, _ = model.transcribe(src, vad_filter=True)

with open(out, "w", encoding="utf-8") as f:
    for i, s in enumerate(segments, 1):
        f.write(f"{i}\n{ts(s.start)} --> {ts(s.end)}\n{s.text.strip()}\n\n")
        f.flush()
        print(ts(s.end), s.text.strip(), flush=True)

print(f"Saved: {out}")
