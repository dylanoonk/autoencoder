import os
import sys
import uuid
import subprocess
from pathlib import Path
from tqdm import tqdm


#ffmpeg -i "C:\Applications\FFMPEG\aa.mp4" "frames/out-%03d.jpg"

args = sys.argv[1:]
INPUT_FOLDER = args[0]
if len(args) > 1:
    OUTPUT_FOLDER = args[1]
else: 
    OUTPUT_FOLDER = "frames"

def main():
    recordings_dir = Path(INPUT_FOLDER)
    videos = []

    for video_path in recordings_dir.rglob("*.mp4"):
        videos.append(str(video_path))

    for video in tqdm(videos):
        subprocess.run(['ffmpeg', '-i', video, f'{OUTPUT_FOLDER}/{uuid.uuid4()}-%03d.png'])




if __name__ == "__main__":
    main()
