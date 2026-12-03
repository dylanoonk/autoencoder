import os
import sys
from pathlib import Path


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

    print(videos)




if __name__ == "__main__":
    main()
