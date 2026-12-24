# Sentinel mode: where it stands (parked 12 Dec 2026)

Nitish parked Sentinel mode to build v3 first. v3 stays the default and final design.

## What it is
An extra skin modelled on his first reel figure (a glowing head and shoulders made of contour lines, an amber face core, particle hair, gold neck veins, mountains with gold rivers), in Ultron red. It reacts to the same 10 states as v3 and has a dramatic entrance like his second reel.

## Files
- gemini/sentinel-gemini-red.png: his red Gemini render. Every frame is built from its pixels.
- sentinel-mode-latest-preview.mp4: latest full render, made after the reaction rebuild and not reviewed as a whole (540 px, 30 fps, about 32 s: entrance, then all 10 states).
- sentinel-mode-reactions-clip.mp4: the listening and speaking clip he judged "still not natural".
- sentinel-mode-round7-preview.mp4 and .gif: the preview sent before the reaction rebuild.
- sentinel-mode-latest-still.png and sentinel-mode-latest-vs-reel.jpg: latest still, and a side by side (reel, his Gemini image, idle, speaking).
- source/: renderer (make_sentinel_mode.py = sent_head.py + plate_tail2.py), quilt.py (rebuilds the side strips), render_pack.sh, and sentinel-plate-square.png (the prepared square plate, passed in with GSQ=...).

## Reviewer scores (independent review agents)
- The look: 87–88% against the reel figure and 89–94% against his red image. The centre matches closely. The extra width the square frame needs is now rebuilt from real patches of his mountains, so it is sharp with no seams, but that version has not been re-scored.
- Motion: whole-image warps scored 88–89%, but he found them distorted. The rebuild moves the head as one solid piece on the neck, with human nod timing and the jaw and glow driven by one speech track. It went 72% → 80% → 88% on a reaction clip. He still found it not natural.

## The limit
It is one flat 2D image. A real head turn or nod shows new surface and parallax that a flat picture doesn't have, so moving the picture reads as a cut-out sliding. Timing and sync can be tuned, but they can't create that depth. Ways forward:
1. Rebuild the figure as a true 3D particle head (a head mesh with contour-line shading and real rotation), using his image only as the look target. This is the most natural option and the most work.
2. A depth map estimated from his image plus a 2.5D parallax head. This is better than flat warps but still limited on turns.
3. An image-to-video AI model (for example Gemini/Veo or similar) given his image and a prompt for nodding and talking, then looped. This is the quickest to look human, but it gives less control over the states.

## In this repo (branch feat/sentinel-mode, 14 Dec 2026)
This folder is an experiment only. Nothing in the app imports it, and it is not merged into main.
- Included: source/, gemini/ (his red image and the reel reference frame), sentinel-mode-reactions-clip.mp4 and sentinel-mode-latest-preview.mp4.
- Left out: the .gif previews, round 5 and round 7 renders, and the latest still and side by side images.
- The scripts find the Gemini image at ../gemini/ by themselves (or set GEM_SRC). Pass GSQ=source/sentinel-plate-square.png to use the prepared plate.
- `bash source/render_pack.sh` renders the preview, contact sheet, state stills and side by side into out/ (git-ignored). Needs python3 with opencv-python, numpy and pillow, plus ffmpeg.
- One frame: `GSQ=source/sentinel-plate-square.png OUTS=540 ONLY=90 HUD=0 python3 source/make_sentinel_mode.py out/frames 605 30`

## Next fixes (motion, from his review of the reactions clip)
1. The mouth moves late against the words.
2. The head keeps bobbing after the last word.
3. The jaw looks stiff.
