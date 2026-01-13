import whisper
from moviepy import VideoFileClip

VIDEO_PATH = "video.mp4"
AUDIO_PATH = "audio.wav"
OUTPUT_TEXT = "hasil.txt"

print("🔊 Extracting audio...")
video = VideoFileClip(VIDEO_PATH)
video.audio.write_audiofile(AUDIO_PATH, logger=None)

print("🧠 Loading Whisper model...")
model = whisper.load_model("small")

print("✍️ Transcribing...")
result = model.transcribe(
    AUDIO_PATH,
    language="id",
    task="transcribe",
    fp16=False,
    temperature=0.0,
    no_speech_threshold=0.6
)

paragraphs = []
current = ""

for seg in result["segments"]:
    text = seg["text"].strip()
    if len(current) + len(text) < 200:
        current += " " + text
    else:
        paragraphs.append(current.strip())
        current = text

if current:
    paragraphs.append(current.strip())

with open(OUTPUT_TEXT, "w", encoding="utf-8") as f:
    for p in paragraphs:
        f.write(p + "\n\n")

print("✅ Transkripsi selesai")
