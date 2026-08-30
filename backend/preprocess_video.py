# backend/preprocess_video.py
import os
import subprocess
from config import VIDEOS_DIR, AUDIOS_DIR

os.makedirs(AUDIOS_DIR, exist_ok=True)

def convert_videos_to_audios():
    files = os.listdir(VIDEOS_DIR)
    for file in files:
        if not file.lower().endswith((".mp4", ".mkv", ".mov", ".avi")):
            continue

        tutorial_number = file.split("_")[0]
        file_name = file.split("_")[1].split("-Sigma")[0].replace("-", " ")

        print(f"Converting: {file} -> {tutorial_number}_{file_name}.mp3")

        subprocess.run([
            "ffmpeg",
            "-y",
            "-i", os.path.join(VIDEOS_DIR, file),
            os.path.join(AUDIOS_DIR, f"{tutorial_number}_{file_name}.mp3")
        ])

if __name__ == "__main__":
    convert_videos_to_audios()
