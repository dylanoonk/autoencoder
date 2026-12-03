import os
import sys
import hashlib
import subprocess
from pathlib import Path
from tqdm import tqdm


#ffmpeg -i "C:\Applications\FFMPEG\aa.mp4" "frames/out-%03d.jpg"
#ffmpeg -i input.mp4 -vf "scale=96:96" frame_%04d.png


args = sys.argv[1:]
INPUT_FOLDER = args[0]
if len(args) > 1:
    OUTPUT_FOLDER = args[1]
else: 
    OUTPUT_FOLDER = "frames"

if not Path(OUTPUT_FOLDER).exists():
    os.mkdir(OUTPUT_FOLDER)


def get_file_md5(file_path):
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    recordings_dir = Path(INPUT_FOLDER)
    videos = []

    for video_path in recordings_dir.rglob("*.mp4"):
        videos.append(str(video_path))

    for video in tqdm(videos):
        subprocess.run(['ffmpeg', '-i', video, '-vf','scale=96:96' , f'{OUTPUT_FOLDER}/{get_file_md5(video)}-%03d.jpg'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)




if __name__ == "__main__":
    main()
