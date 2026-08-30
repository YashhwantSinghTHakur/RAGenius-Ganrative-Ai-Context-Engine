# backend/create_chunks.py
import whisper
import json
import os
from config import AUDIOS_DIR, JSONS_DIR

os.makedirs(JSONS_DIR, exist_ok=True)

# You can change "medium" to "small" / "base" if GPU/CPU is weak
model = whisper.load_model("medium")

def create_chunks_from_audios():
    audios = os.listdir(AUDIOS_DIR)

    for audio in audios:
        if "_" in audio and audio.lower().endswith(".mp3"):
            number = audio.split("_")[0]
            title = audio.split("_")[1][:-4]  # remove .mp3

            print(f"Transcribing: {audio} -> chunks JSON")

            result = model.transcribe(
                audio=os.path.join(AUDIOS_DIR, audio),
                language="hi",      # Hindi speech
                task="translate",   # translate to English
                word_timestamps=False
            )

            chunks = []
            for segment in result["segments"]:
                chunks.append({
                    "number": number,
                    "title": title,
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"]
                })

            chunks_with_metadata = {
                "chunks": chunks,
                "text": result["text"]
            }

            with open(os.path.join(JSONS_DIR, f"{audio}.json"), "w", encoding="utf-8") as f:
                json.dump(chunks_with_metadata, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    create_chunks_from_audios()
