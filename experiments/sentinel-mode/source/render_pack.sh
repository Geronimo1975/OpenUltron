#!/usr/bin/env bash
# Renders the Sentinel mode preview (540 px loop with entrance) and 1080 px state stills,
# plus a side-by-side against the reel frame and the red Gemini image.
# Run from anywhere: bash experiments/sentinel-mode/source/render_pack.sh
# Output goes to experiments/sentinel-mode/out/ (git-ignored). Needs python3 with opencv-python, numpy, pillow, and ffmpeg.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
GEM="$HERE/../gemini"
OUT="$HERE/../out"
PY="${PYTHON:-python3}"
export GSQ="$HERE/sentinel-plate-square.png"
mkdir -p "$OUT" && cd "$OUT"
mkdir -p seq review
rm -rf t540n && mkdir t540n
OUTS=540 HUD=0 "$PY" "$HERE/make_sentinel_mode.py" t540n 605 30 >/dev/null 2>&1
OUTS=540 MODE=intro HUD=0 "$PY" "$HERE/make_sentinel_mode.py" t540n 605 30 >/dev/null 2>&1
"$PY" - <<'PY'
import os,glob
for f in glob.glob('seq/*'): os.remove(f)
L=sorted(glob.glob('t540n/i*.png'))+[f't540n/f{i:04d}.png' for i in list(range(45,738))+list(range(0,45))]
for k,f in enumerate(L): os.symlink(os.path.abspath(f),f'seq/{k:05d}.png')
PY
ffmpeg -y -loglevel error -framerate 30 -i seq/%05d.png -c:v libx264 -crf 18 -preset slow -pix_fmt yuv420p -movflags +faststart review/preview.mp4
ffmpeg -y -loglevel error -i review/preview.mp4 -vf "fps=1,scale=270:270,tile=8x4" -frames:v 1 review/contact.jpg
rm -rf t1080 && mkdir t1080
OUTS=1080 ONLY=90,330,786,930,1145,1260,1374 HUD=0 "$PY" "$HERE/make_sentinel_mode.py" t1080 1210 60 >/dev/null 2>&1
REEL="$GEM/sentinel-reference-frame.png" GRED="$GEM/sentinel-gemini-red.png" "$PY" - <<'PY'
import os,cv2,numpy as np,shutil
m={90:'idle',330:'listening',786:'thinking_hard',930:'tool',1145:'speaking',1260:'done',1374:'error'}
for k,v in m.items(): shutil.copy(f't1080/f{k:04d}.png',f'review/mine_{v}.png')
def fit(im):
    h,w=im.shape[:2]; k=720/h; return cv2.resize(im,(int(w*k),720))
row=[fit(cv2.imread(os.environ['REEL'])),fit(cv2.imread(os.environ['GRED'])),cv2.resize(cv2.imread('review/mine_idle.png'),(720,720)),cv2.resize(cv2.imread('review/mine_speaking.png'),(720,720))]
cv2.imwrite('review/sbs_all.jpg',np.hstack(row),[cv2.IMWRITE_JPEG_QUALITY,90])
PY
echo "done: $OUT/review"
