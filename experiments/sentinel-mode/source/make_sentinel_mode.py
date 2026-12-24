"""Ultron · SENTINEL MODE, modelled on the contour-line bust in Nitish's reel, in Ultron red.

A tall faceless egg head of horizontal contour lines with a bright rim, a warm glow in the lower face whose
lines ripple as it talks, a flame of embers off the crown, a slender neck flaring into broad shoulders,
dotted field arcs on the chest, gold veins down the neck, sound rings, and particle mountains on both sides.
It tilts toward you and nods while you talk, looks away to think, drops its head on hard problems,
nods as it speaks, gives one clear nod when done, and shakes its head and dims on an error.

usage: python3 make_sentinel.py <out dir> [size] [fps]     (ONLY=1,2,3 renders just those frames)
"""
import math
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
S = int(sys.argv[2]) if len(sys.argv) > 2 else 1080
FPS = int(sys.argv[3]) if len(sys.argv) > 3 else 60
W = H = S
SC = S / 1080
TAU = 2 * math.pi
CX, CY = W * 0.5, H * 0.307
RU = S * 0.150                      # pixels per model unit

# ------------------------------------------------------------------ states (same 10 as the default core)
STATES = [("idle",    "IDLE",               "waiting for “Ultron”",             2.6),
          ("wake",    "WAKE WORD",          "heard “Ultron”",                   1.6),
          ("listen",  "LISTENING",          "taking in your voice",             2.8),
          ("easy",    "THINKING · EASY",    "quick answer, no tools",           2.2),
          ("normal",  "THINKING · NORMAL",  "a few steps",                      2.4),
          ("hard",    "THINKING · HARD",    "deep reasoning, many tool rounds", 3.2),
          ("tool",    "USING A TOOL",       "opening Calculator",               2.6),
          ("speak",   "SPEAKING",           "“Done, sir. It's 4,096.”",         3.2),
          ("success", "DONE",               "task complete",                    1.8),
          ("error",   "ERROR",              "couldn't reach the brain",         2.2)]
STATUS = {"idle": "STANDBY", "wake": "AWAKE", "listen": "LISTENING", "easy": "THINKING", "normal": "THINKING",
          "hard": "THINKING", "tool": "WORKING", "speak": "SPEAKING", "success": "DONE", "error": "ERROR"}
NAMES = ["energy", "flow", "effort", "tool", "dim", "bright", "eopen", "ebright", "smile", "ringv", "aura", "breath", "heart",
         "yaw", "pitch", "roll", "lean"]
#            energy flow effort tool dim  bright eopen ebri smile ringv aura breath heart  yaw    pitch  roll   lean
P = {"idle":    [0.05, 0.25, 0, 0, 0, 0.85, 0.80, 0.55, 0.00, 0.10, 0.25, 0.22, 1.00,  0.14, -0.04,  0.02, 0.00],
     "wake":    [0.35, 0.60, 0, 0, 0, 1.15, 1.25, 1.30, 0.00, 0.40, 0.60, 0.30, 1.30,  0.00,  0.07,  0.00, 0.06],
     "listen":  [0.18, 0.35, 0, 0, 0, 1.00, 1.00, 0.90, 0.10, -0.55, 0.35, 0.25, 1.10, -0.06,  0.00,  0.15, 0.09],
     "easy":    [0.35, 0.60, 1, 0, 0, 1.00, 0.85, 0.85, 0.00, 0.15, 0.45, 0.27, 1.15,  0.20,  0.13, -0.05, 0.00],
     "normal":  [0.60, 0.90, 2, 0, 0, 1.08, 0.72, 0.95, 0.00, 0.20, 0.65, 0.30, 1.30, -0.22,  0.15,  0.06, 0.00],
     "hard":    [1.00, 1.60, 3, 0, 0, 1.22, 0.45, 1.25, 0.00, 0.30, 1.00, 0.38, 1.65,  0.05, -0.17, -0.07, 0.05],
     "tool":    [0.45, 1.00, 0, 1, 0, 1.05, 0.90, 0.95, 0.00, 0.20, 0.55, 0.28, 1.25,  0.44, -0.05,  0.02, 0.00],
     "speak":   [0.45, 0.55, 0, 0, 0, 1.10, 1.00, 1.00, 0.15, 0.80, 0.50, 0.30, 1.20,  0.00,  0.02, -0.03, 0.07],
     "success": [0.25, 0.50, 0, 0, 0, 1.25, 0.95, 1.20, 1.00, 0.35, 0.50, 0.26, 1.10,  0.00,  0.04,  0.06, 0.02],
     "error":   [0.00, 0.10, 0, 0, 1, 0.60, 0.40, 0.30, 0.00, 0.05, 0.10, 0.18, 0.75, -0.16, -0.27,  0.09, -0.04]}
BLEND = 0.6
starts = np.cumsum([0] + [s[3] for s in STATES])
TOTAL = float(starts[-1])
N = int(round(TOTAL * FPS))


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def params_at(t):
    i = min(int(np.searchsorted(starts, t, side="right") - 1), len(STATES) - 1)
    local = t - starts[i]
    k = float(smoothstep(local / BLEND))
    v = np.array(P[STATES[i - 1][0]], float) * (1 - k) + np.array(P[STATES[i][0]], float) * k
    d = dict(zip(NAMES, v))
    d["i"], d["local"] = i, local
    return d


TL = [params_at(f / FPS) for f in range(N)]


def integrate(key, scale, signed=False):
    acc, out = 0.0, []
    for p in TL:
        out.append(acc)
        acc += p[key] * scale / FPS
    cycles = round(acc) if signed else max(1, round(acc))
    if abs(acc) < 1e-6:
        return np.array(out)
    return np.array(out) * cycles / acc


FLOWP = integrate("flow", 1.0)
RINGP = integrate("ringv", 1.1, signed=True)
AURAP = integrate("aura", 0.55)
BREATH = integrate("breath", 1.0)
HEART = integrate("heart", 1.0)
SCAN = integrate("flow", 0.7)


def ix(key):
    return [s[0] for s in STATES].index(key)


def T(key):
    return float(starts[ix(key)])


def DUR(key):
    return STATES[ix(key)][3]


def voice(t, t0, t1, rate):
    if not (t0 <= t < t1):
        return 0.0
    env = min(1.0, (t - t0) / 0.2, (t1 - t) / 0.3)
    syl = abs(math.sin(TAU * rate * (t - t0))) * (0.6 + 0.4 * math.sin(TAU * 1.3 * (t - t0) + 1))
    return max(0.0, env) * (0.3 + 0.7 * syl)


def pulse_after(t, t0, rise, decay, length):
    if not (t0 <= t < t0 + length):
        return 0.0
    return float(smoothstep((t - t0) / rise)) * math.exp(-max(0.0, t - t0 - rise) / decay)


# ------------------------------------------------------------------ body language
# the pose follows each state's target through a soft spring (a little overshoot reads as alive),
# then gestures ride on top: nods, a head shake, blinks and a small idle sway
def spring_pose():
    keys = ["yaw", "pitch", "roll", "lean"]
    tgt = np.array([[p[k] for k in keys] for p in TL])
    w0, z = TAU * 1.35, 0.72
    x = tgt[-1].copy()
    v = np.zeros(4)
    out = np.zeros_like(tgt)
    for rep in range(2):
        for f in range(N):
            a = w0 * w0 * (tgt[f] - x) - 2 * z * w0 * v
            v += a / FPS
            x += v / FPS
            out[f] = x
    return out


POSE = spring_pose()


def nod(t, t0, amp, dur=0.55):
    s = (t - t0) / dur
    if not (0 <= s < 1):
        return 0.0
    return -amp * (0.5 - 0.5 * math.cos(TAU * s)) * (1 - 0.25 * s)


NODS = [(T("wake") + 0.75, 0.035, 0.5),
        (T("listen") + 0.55, 0.075, 0.55), (T("listen") + 1.35, 0.065, 0.5), (T("listen") + 2.1, 0.05, 0.5),
        (T("easy") + 1.45, 0.06, 0.5),
        (T("tool") + 1.95, 0.05, 0.5),
        (T("speak") + 0.35, 0.05, 0.45), (T("speak") + 1.05, 0.08, 0.5), (T("speak") + 1.8, 0.05, 0.45), (T("speak") + 2.5, 0.07, 0.5),
        (T("success") + 0.05, 0.19, 0.75)]
BLINKS = [1.1, T("wake") + 1.15, T("listen") + 1.8, T("easy") + 0.4, T("normal") + 1.5, T("tool") + 0.3, T("tool") + 2.1,
          T("speak") + 1.5, T("success") + 1.2]


def gestures(f, t):
    th = TAU * f / N
    yaw, pitch, roll, lean = POSE[f]
    # small living sway, stronger when idle
    calm = 1 - 0.6 * TL[f]["energy"]
    yaw += calm * (0.035 * math.sin(th * 3 + 0.4) + 0.02 * math.sin(th * 7 + 1.3))
    pitch += calm * 0.015 * math.sin(th * 5 + 2.0)
    roll += calm * 0.012 * math.sin(th * 4 + 0.7)
    for t0, amp, dur in NODS:
        pitch += nod(t, t0, amp, dur)
    # error: a slow shake of the head, then it settles low
    te = t - T("error") - 0.15
    if 0 <= te < 1.6:
        yaw += 0.16 * math.sin(TAU * 1.6 * te) * math.exp(-te / 0.55) * float(smoothstep(te / 0.15))
    # thinking hard: tiny restless movements, like working something out
    e = TL[f]["effort"]
    if e > 2.0:
        k = (e - 2.0)
        yaw += k * 0.018 * math.sin(t * 5.3)
        pitch += k * 0.012 * math.sin(t * 3.7 + 1)
    blink = 0.0
    for b in BLINKS:
        s = (t - b) / 0.17
        if 0 <= s < 1:
            blink = max(blink, math.sin(math.pi * s) ** 1.5)
    return yaw, pitch, roll, lean, blink


import os


# =====================================================================================================
# SENTINEL MODE, plate renderer. The figure IS Nitish's own red render of the reel figure (Gemini), framed
# like the reel; it is brought to life by warps and light driven by the state timeline above.
# =====================================================================================================
PW = 400                                   # plate grid used for masks (PW x PW)
U = S / PW
PCX = 200.0
GEM_SRC = os.environ.get("GEM_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gemini", "sentinel-gemini-red.png")

# --- state tweaks so every state has its own look (listen tilts in, tool looks aside)
P["listen"] = [0.18, 0.35, 0, 0, 0, 1.00, 1.00, 0.90, 0.10, -0.85, 0.35, 0.25, 1.10, 0.00, 0.05, 0.09, 0.10]
P["hard"] = P["hard"][:14] + [-0.06] + P["hard"][15:]
P["wake"] = P["wake"][:14] + [0.0] + P["wake"][15:]
P["error"] = P["error"][:14] + [-0.11] + P["error"][15:]
P["tool"] = [0.45, 1.00, 0, 1, 0, 1.05, 0.90, 0.95, 0.00, 0.10, 0.55, 0.28, 1.25, 0.34, -0.03, 0.03, 0.00]
P["easy"] = [0.30, 0.55, 1, 0, 0, 1.00, 0.85, 0.85, 0.00, 0.10, 0.45, 0.27, 1.15, 0.14, 0.12, -0.05, 0.00]
TL = [params_at(f / FPS) for f in range(N)]
FLOWP = integrate("flow", 1.0)
RINGP = integrate("ringv", 0.7, signed=True)
BREATH = integrate("breath", 1.0)
HEART = integrate("heart", 1.0)
SCAN = integrate("effort", 0.30)
POSE = spring_pose()
NODS += [(T("speak") + 2.95, 0.05, 0.4), (T("listen") + 0.15, 0.03, 0.4)]
NODS[:] = [(a, (0.3 if b > 0.15 else b), c) for (a, b, c) in NODS if abs(a - (T("wake") + 0.75)) > 1e-6]
_gest_base = gestures


_G = {"shake": 0.0}


def gestures(f, t):
    yaw, pitch, roll, lean, blink = _gest_base(f, t)
    te = t - T("error") - 0.35
    _G["shake"] = 0.0
    if 0 <= te < 1.8:                       # a clear shake of the head after the first tear
        env_ = math.exp(-te / 0.6) * float(smoothstep(te / 0.1))
        yaw += 0.25 * math.sin(TAU * 3.4 * te) * env_
        _G["shake"] = 16.0 * math.sin(TAU * 3.4 * te) * env_
    tw_ = t - T("wake")                     # wake: the head lifts as the ring goes out (positive pitch = up)
    if 0 <= tw_ < 1.3:
        pitch += 0.16 * math.sin(math.pi * min(1.0, tw_ / 1.3)) ** 0.7
    td = t - T("success") - 0.25            # done: a firm nod
    if 0 <= td < 1.0:
        pitch += 0.32 * math.sin(TAU * td / 1.0 * 1.0) * math.exp(-td / 0.5) * float(smoothstep(td / 0.1))
    return yaw, pitch, roll, lean, blink


def gemini_square():
    """His Gemini render, framed as in the reel (head about 45% of the height). Where his portrait image ends,
    the picture fades softly into the same dark background (no invented or mirrored scenery)."""
    im = cv2.imread(GEM_SRC)
    h, w = im.shape[:2]
    k = w / 1530
    m = np.zeros((h, w), np.uint8)                         # remove the small Gemini mark, bottom right
    cv2.circle(m, (int(1410 * k), int(2604 * h / 2720)), int(48 * k), 255, -1)
    im = cv2.inpaint(im, m, 9, cv2.INPAINT_TELEA).astype(np.float32)
    side = int(round(2346 * k))
    top = int(round(318 * h / 2720))
    padx = (side - w) // 2
    # where his portrait is narrower than the square, his own outer mountains are widened smoothly (the figure in
    # the middle is untouched): nothing is copied, mirrored or invented
    ZOOM = 1.12
    vis0 = side * (1 - 1 / ZOOM) / 2 - 6 * k            # first plate column that shows after the final crop
    cL, cR = 470 * k, w - 470 * k                       # his columns kept 1:1 (head, neck, inner shoulders)
    X = np.arange(side, dtype=np.float32)

    def outer(u, L, G):                                 # plate distance u outside the kept zone -> his columns
        tr = 50.0 * k
        r1 = (G - tr) / max(L - tr, 1.0)
        sm = np.clip(u / (2 * tr), 0, 1)
        r = 1 - (1 - r1) * (sm * sm * (3 - 2 * sm))
        return np.cumsum(r) if False else None

    gx = X - padx
    uL = (padx + cL) - X
    uR = X - (padx + cR)
    L = (padx + cL) - vis0
    G = cL
    tr = 60.0 * k
    r1 = (G - tr) / (L - tr)
    def integ(u):
        u = np.maximum(u, 0)
        a_ = np.minimum(u, 2 * tr)
        t_ = a_ / (2 * tr)
        smi = 2 * tr * (t_ ** 3 - t_ ** 4 / 2)                # integral of smoothstep over [0, a_]
        part = a_ - (1 - r1) * smi
        return part + np.maximum(u - 2 * tr, 0) * r1
    gx = np.where(uL > 0, cL - integ(uL), gx)
    gx = np.where(uR > 0, cR + integ(uR), gx)
    gx = np.clip(gx, 0, w - 1).astype(np.float32)
    mapx = np.repeat(gx[None, :], h, 0)
    mapy = np.repeat(np.arange(h, dtype=np.float32)[:, None], side, 1)
    # the broad shapes are widened, but the fine particles keep their own size (sampled 1:1)
    lf = cv2.GaussianBlur(im, (0, 0), 2.4 * k)
    hf = im - lf
    gh = X - padx
    gh = np.where(uL > 0, cL - uL, gh)
    gh = np.where(uR > 0, cR + uR, gh)
    span = cL - 80 * k
    over = np.maximum(-gh, gh - (w - 1))                                     # how far past his edge
    ghw = np.where(gh < 0, np.mod(gh, span) + 40 * k, gh)                  # wrap within his own terrain
    ghw = np.where(gh > w - 1, (w - 1) - np.mod((w - 1) - gh, span) - 40 * k, ghw)
    ghc = np.clip(gh, 0, w - 1)
    ws = np.clip(over / (70 * k), 0, 1)
    ws = (ws * ws * (3 - 2 * ws))[None, :, None]
    m1 = np.repeat(ghc.astype(np.float32)[None, :], h, 0)
    m2 = np.repeat(ghw.astype(np.float32)[None, :], h, 0)
    hfo = cv2.remap(hf, m1, mapy, cv2.INTER_LINEAR) * (1 - ws) + cv2.remap(hf, m2, mapy, cv2.INTER_LINEAR) * ws
    # fade the hard-clamped edge column in the near band as well
    hfo = hfo * (1 - 0.7 * np.exp(-((over - 35 * k) / (30 * k)) ** 2) * (over > 0))[None, :, None]
    boost = 1.0 + 0.5 * np.clip((np.maximum(uL, uR) - 60 * k) / (200 * k), 0, 1)[None, :, None]
    full = cv2.remap(lf, mapx, mapy, cv2.INTER_CUBIC) + hfo * boost
    full = full[top:top + side]
    if full.shape[0] < side:
        full = cv2.copyMakeBorder(full, 0, side - full.shape[0], 0, 0, cv2.BORDER_REPLICATE)
    return np.clip(full, 0, 255).astype(np.uint8)


def build_plate():
    yy, xx = np.mgrid[0:PW, 0:PW].astype(np.float32)
    ax = np.abs(xx - PCX)
    _gq = os.environ.get("GSQ")
    hi = cv2.imread(_gq) if _gq and os.path.exists(_gq) else gemini_square()
    sq = cv2.resize(hi, (PW, PW), interpolation=cv2.INTER_AREA).astype(np.float32)
    b, g, r = sq[..., 0], sq[..., 1], sq[..., 2]
    w = np.clip((g / (r + 1) - 0.30) / 0.25, 0, 1) * np.clip((r - 110) / 70, 0, 1)
    I = np.clip((np.maximum(r * 0.75, g) + 0.25 * r - 25) / 200, 0, 1.2)
    hiS = cv2.resize(hi, (S, S), interpolation=cv2.INTER_AREA if S < hi.shape[0] else cv2.INTER_LANCZOS4)
    rgb = hiS[..., ::-1].astype(np.float32) / 255.0
    # the extended sides fall away into darkness; background pulled to near-black maroon like his render
    side = 1 - 0.0 * ax
    rgb = rgb * cv2.resize(side, (S, S))[..., None]
    lumS = rgb.max(-1, keepdims=True)
    rgb = rgb * np.clip((lumS - 0.035) / 0.10, 0.55, 1.0)  # crush the glowy floor a little

    def ell(cx, cy, rx, ry, feather):
        e = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        return smoothstep((1 - e) / feather + 0.5)

    face = ell(PCX, 173, 38, 52, 0.5)
    mf = cv2.GaussianBlur(np.clip(w * 1.3, 0, 1) * face, (0, 0), 2.0)
    faceblob = ell(PCX, 175, 33, 47, 0.9)
    mv = np.clip(w, 0, 1) * (1 - ell(PCX, 173, 48, 68, 0.4))
    # head region that moves rigidly: wide over the crown flame (dark sky round it), head-width lower down,
    # the neck bends partially. Falloff sits in empty space so nothing smears.
    upper = smoothstep((92 - ax) / 28)
    lower = smoothstep((76 - ax) / 16)
    kblend = smoothstep((yy - 125) / 30)
    mh = upper * (1 - kblend) + lower * kblend
    mh = mh * smoothstep((249 - yy) / 14)
    nk = smoothstep((288 - yy) / 44) * smoothstep((55 - ax) / 22) * (yy > 178)
    mh = np.maximum(mh, nk)
    mh = cv2.GaussianBlur(mh, (0, 0), 2.5)
    sphere = smoothstep((60 - ax) / 6) * smoothstep((249 - yy) / 12) * smoothstep((yy - 53) / 12)
    body = smoothstep((yy - 235) / 42) * smoothstep((190 - ax) / 40)
    lum = np.clip(I, 0, 1.2)
    neckz = smoothstep((40 - ax) / 13) * (yy > 253)
    scoord = neckz * (yy - 253) + (1 - neckz) * (ax + 60)
    mx = cv2.dilate(lum, np.ones((3, 3), np.uint8))
    tw = ((lum >= mx - 1e-6) & (lum > 0.45)).astype(np.float32)
    rng = np.random.default_rng(7)
    twph = rng.random((PW, PW)).astype(np.float32)

    def up(a, interp=cv2.INTER_LINEAR):
        return cv2.resize(a, (S, S), interpolation=interp)

    pl = dict(base=rgb.astype(np.float32), mf=up(mf), faceblob=up(faceblob), mv=up(mv), mh=up(mh),
              sphere=up(cv2.GaussianBlur(sphere, (0, 0), 1.5)), body=up(body), lum=up(lum),
              s=up(scoord.astype(np.float32)), tw=up(tw * (0.5 + 0.5 * twph)), twph=up(twph, cv2.INTER_NEAREST),
              lumhi=lumS[..., 0])
    ns = [cv2.GaussianBlur(rng.standard_normal((PW, PW)).astype(np.float32), (0, 0), 9) for _ in range(4)]
    kk = 1 / (ns[0].std() + 1e-6)
    pl["noise"] = [up(n * kk) for n in ns]
    rn = cv2.GaussianBlur(rng.standard_normal((PW, PW)).astype(np.float32), (0, 0), 1.4)
    pl["rnoise"] = up(rn / (rn.std() + 1e-6))
    return pl


PL = None
YY, XX = None, None


def init():
    global PL, YY, XX
    if PL is None:
        PL = build_plate()
        YY, XX = np.mgrid[0:S, 0:S].astype(np.float32)


def P2(x, y):
    return x * U, y * U


HEADC = P2(PCX, 154)
FACEC = P2(PCX, 175)
PIVOT = P2(PCX, 279)
CROWN = P2(PCX, 53)
HEAD_R = 56 * U                            # half width of the head (sphere radius for turns)


def warp_maps(yaw, pitch, roll, lean, breath, vs, t, flowph, glitch):
    mh, body, sph, fb = PL["mh"], PL["body"], PL["sphere"], PL["faceblob"]
    X, Y = XX, YY
    sx, sy = X.copy(), Y.copy()
    # breathing + leaning in: the bust scales gently about the bottom centre
    sc = 1 + 0.0055 * breath + 0.07 * lean
    bx, by = S * 0.5, S * 1.02
    k = np.maximum(body, mh)
    sx = bx + (sx - bx) / (1 + (sc - 1) * k)
    sy = by + (sy - by) / (1 + (sc - 1) * k)
    # roll: tilt about the neck
    px, py = PIVOT
    th = -roll * 0.55 * mh
    c, s_ = np.cos(th), np.sin(th)
    dx, dy = sx - px, sy - py
    sx = px + c * dx - s_ * dy
    sy = py + s_ * dx + c * dy
    # turn (yaw) as a real rotation of the egg: the surface lines slide across it and foreshorten,
    # the outline barely moves, plus a small shift of the whole head
    hx, hy = HEADC
    phi = yaw * 0.5
    u = np.clip((sx - hx) / HEAD_R, -0.98, 0.98)
    th0 = np.arcsin(u)
    src_u = np.sin(np.clip(th0 - phi, -1.45, 1.45))
    wr = sph * np.clip(1 - u * u, 0, 1) ** 0.8          # the slide fades out toward the rim: no smear
    sx = sx + (src_u - u) * HEAD_R * wr
    # nod (pitch): the face lines slide down/up over the egg, the head dips, a touch of squash
    sy = sy + pitch * 42 * U * mh
    sy = sy + pitch * 10 * U * sph
    squash_y = 1 + 0.06 * pitch
    sy = py + (sy - py) / (1 + (squash_y - 1) * mh)
    sx = sx - yaw * 11 * U * mh - _G["shake"] * U * mh
    # core sits deeper than the rim: extra parallax
    sx = sx - yaw * 6 * U * fb
    sy = sy + pitch * 7 * U * fb
    # speaking: the lower face opens and its contour lines ripple outward in syllables
    if vs > 1e-3:
        fy = FACEC[1]
        lowf = fb * smoothstep((Y - (fy - 34 * U)) / (40 * U))
        sy = sy - vs * 2.4 * U * np.sin(TAU * (Y / (13 * U)) - t * 13.0) * lowf
        dxm = (X - FACEC[0]) / U                        # the lines part around a curved mouth line in syllables
        ym = fy + 9 * U + 1.6 * U * np.sin(dxm / 7.0 + 0.6) - 0.012 * U * dxm ** 2
        op = vs * 6.0 * U * np.exp(-(np.abs(dxm) / 22.0) ** 4)
        sy = sy + np.tanh((Y - ym) / (5 * U)) * op * fb
        sy = (fy - 20 * U) + (sy - (fy - 20 * U)) / (1 + 0.07 * vs * lowf)
        sx = FACEC[0] + (sx - FACEC[0]) / (1 + 0.05 * vs * lowf)
    n1, n2, n3, n4 = PL["noise"]
    a = 0.30 * U
    sx = sx + a * (n1 * math.cos(flowph) + n2 * math.sin(flowph))
    sy = sy + a * (n3 * math.cos(flowph) + n4 * math.sin(flowph))
    if glitch > 0.15:
        rng = np.random.default_rng(int(t * 30))
        for _ in range(6):
            y0 = rng.uniform(0.15, 0.85) * S
            hgt = rng.uniform(3, 14) * U
            off = rng.uniform(-1, 1) * 16 * U * glitch
            sx = sx + ((Y > y0) & (Y < y0 + hgt)) * off
    return sx.astype(np.float32), sy.astype(np.float32)


def remap(img, mx, my):
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def ring_layer(t, ringph, amp, burst, inward=False):
    buf = np.zeros((S, S), np.float32)
    hx, hy = HEADC
    if amp > 0.01:
        for kk in range(6):
            fr = (kk + ringph % 1.0) / 6.0
            r = (85 + 240 * fr) * U
            a = amp * math.sin(math.pi * fr) ** 1.6
            cv2.ellipse(buf, (int(hx * 16), int(hy * 16)), (int(r * 0.86 * 16), int(r * 16)), 0, 0, 360, a,
                        max(1, int(0.9 * U)), cv2.LINE_AA, 4)
    for (r0, a0) in burst:
        if a0 > 0.01:
            cv2.ellipse(buf, (int(hx * 16), int(hy * 16)), (int(r0 * 0.86 * U * 16), int(r0 * U * 16)), 0, 0, 360,
                        min(a0, 1.0), max(1, int((1.2 + 1.8 * max(0.0, a0 - 1.0)) * U)), cv2.LINE_AA, 4)
    buf = buf * (1 - 0.95 * PL["mh"])
    buf = buf * (1 - 0.9 * np.clip((YY - (hy + 75 * U)) / (40 * U), 0, 1))
    return cv2.GaussianBlur(buf, (0, 0), 0.7 * U) + 0.5 * cv2.GaussianBlur(buf, (0, 0), 4 * U)


def embers(t, energy, n=150, seed=3, life=TOTAL / 9):
    rng = np.random.default_rng(seed)
    birth = rng.random(n) * life
    xo = rng.normal(0, 15, n)
    vy = 20 + 26 * rng.random(n)
    wob = rng.random(n) * TAU
    buf = np.zeros((S, S), np.float32)
    cx, cy = CROWN
    age = (t + birth) % life
    vis = rng.random(n) < (0.2 + 0.8 * energy)
    x = cx + (xo * (1 + age * 0.5) + 5 * np.sin(age * 3 + wob)) * U
    y = cy - (age * vy + 4) * U
    a = np.sin(np.pi * age / life) * vis * (0.5 + 0.5 * rng.random(n))
    ok = (x >= 0) & (x < S) & (y >= 0) & (y < S)
    np.add.at(buf, (y[ok].astype(int), x[ok].astype(int)), a[ok])
    return cv2.GaussianBlur(buf, (0, 0), 0.8 * U) * 1.8 + cv2.GaussianBlur(buf, (0, 0), 2.5 * U) * 0.8


REDL = np.array([1.0, 0.16, 0.10], np.float32)
EMB = np.array([1.0, 0.42, 0.16], np.float32)
GOLD = np.array([1.0, 0.72, 0.30], np.float32)


def tone(img):
    # identity in the shadows and mids (keeps his render's blacks), soft shoulder for the highlights
    k0 = 0.72
    hi = img > k0
    out = np.where(hi, k0 + (1 - k0) * (1 - np.exp(-(img - k0) / (1 - k0))), img)
    lum_ = out.max(-1, keepdims=True)
    c = np.clip(lum_ / 0.2, 0, 1)
    out = out * (0.9 + 0.1 * c * c * (3 - 2 * c))         # deep blacks like his render
    return np.clip(out, 0, 1)


IDLE_P = dict(zip(NAMES, P["idle"]))


def compose(f, t=None, reveal=None, face_mul=1.0, extra=None, flash=0.0, intro_w=0.0, brighten=None):
    """f: loop frame index driving the state. intro_w>0 replaces the start-of-loop blend with plain idle."""
    init()
    t = f / FPS if t is None else t
    p = dict(TL[f])
    yaw, pitch, roll, lean, blink = gestures(f, t)
    if intro_w > 0:
        for kname in NAMES:
            p[kname] = p[kname] * (1 - intro_w) + IDLE_P[kname] * intro_w
        yaw = yaw * (1 - intro_w) + IDLE_P["yaw"] * intro_w
        pitch = pitch * (1 - intro_w) + IDLE_P["pitch"] * intro_w
        roll = roll * (1 - intro_w) + IDLE_P["roll"] * intro_w
        lean = lean * (1 - intro_w)
        _G["shake"] *= (1 - intro_w)
    breath = math.sin(TAU * BREATH[f])
    flowph = TAU * FLOWP[f]
    key = STATES[p["i"]][0]
    vs = SPEECH_ENV[f] if intro_w <= 0 else float(np.interp(t, np.arange(N) / FPS, SPEECH_ENV))
    _G["jaw"] = JAW[f] if intro_w <= 0 else 0.0
    ev = 1.0 - intro_w                       # no state events (rings, voice, glitch) during the entrance
    vs *= ev
    te = t - T("error")
    glitch = 0.0
    if 0 <= te < DUR("error"):
        glitch = math.exp(-((te - 0.25) / 0.12) ** 2) + 0.7 * math.exp(-((te - 0.85) / 0.08) ** 2) \
            + 0.55 * math.exp(-((te - 1.65) / 0.07) ** 2)
    glitch *= (1 - intro_w)
    if os.environ.get('NOYAW'): yaw = 0.0
    mx, my = warp_maps(yaw, pitch, roll, lean, breath, vs, t, flowph, glitch)

    base = PL["base"] if reveal is None else PL["base"] * reveal[..., None]
    img = remap(base, mx, my)
    jx = np.gradient(mx, axis=1)                 # where the turn squeezes lines together, keep them from piling up bright
    jx = cv2.GaussianBlur(np.abs(jx).astype(np.float32), (0, 0), 3 * U)
    img = img * np.clip(1.0 / np.maximum(jx, 1.0), 0.45, 1.0)[..., None] ** 1.4
    mf = remap(PL["mf"], mx, my)
    mv = remap(PL["mv"], mx, my)
    sc = remap(PL["s"], mx, my)
    tw = remap(PL["tw"], mx, my)
    twph = remap(PL["twph"], mx, my)
    mh = remap(PL["mh"], mx, my)
    lum = remap(PL["lum"], mx, my)
    if reveal is not None:
        rv = remap(reveal, mx, my)
        mf, mv, tw = mf * rv, mv * rv, tw * rv
    if brighten is not None:
        img = img * remap(brighten, mx, my)[..., None]

    # --- the core light: calm when idle, pulses with each syllable, flares on wake and done
    wake = pulse_after(t, T("wake"), 0.12, 0.5, 1.6) * ev
    done = pulse_after(t, T("success"), 0.1, 0.6, 1.8) * ev
    hb = 0.5 + 0.5 * math.sin(TAU * HEART[f])
    g = 1.06 + 0.12 * (p["bright"] - 0.85) + 0.04 * hb + 0.22 * vs + 0.3 * wake + 0.3 * done
    g = min(g, 1.45) * (1 - 0.3 * p["dim"]) * face_mul
    gv = np.array([g ** 0.5, g ** 1.2, g ** 1.6], np.float32) if g < 1 else np.array([g, g ** 0.97, g ** 0.9], np.float32)
    if g < 1:   # dim only the glow, not the fine lines over it
        lp = cv2.GaussianBlur(img, (0, 0), 5 * U)
        img = img + lp * (gv - 1) * mf[..., None]
        img = img * (1 + (gv - 1) * 0.35 * mf[..., None])
    else:
        img = img * (1 + (gv - 1) * mf[..., None])
    core = cv2.GaussianBlur(img * mf[..., None], (0, 0), 14 * U)
    img = img + core * (0.06 + 0.22 * max(0.0, g - 0.95) + 0.55 * vs)

    if _G.get("jaw", 0.0) > 1e-3:              # the mouth opens as the jaw drops: a dark gap between the lips
        jw = _G["jaw"]
        dx_ = (XX - FACEC[0] - _G.get("tx", 0.0)) / U
        ym = FACEC[1] + 9 * U + 0.4 * _G.get("ty", 0.0) + 1.0 * U * np.sin(dx_ / 7.0 + 0.6) - 0.010 * U * dx_ ** 2 + jw * 1.7 * U
        th_ = (0.6 + 1.3 * jw) * U * (1 - 0.6 * np.clip(np.abs(dx_) / 22, 0, 1) ** 2)
        env = np.exp(-(np.abs(dx_) / 20.0) ** 4)
        gap = np.exp(-((YY - ym) / th_) ** 2) * env * np.clip(jw * 1.6, 0, 1)
        img = img * (1 - 0.55 * gap[..., None])
    # --- telemetry: bright pulses run down the gold neck veins and out along the gold rivers
    ph = FLOWP[f]
    tele = np.zeros_like(sc)
    for j in range(2):
        uu = (sc / (150 * U) - ph * (15.0 / 17.0) + 0.5 * j) % 1.0
        tele += np.exp(-((uu - 0.5) / 0.06) ** 2)
    tk = 1.5 + 1.4 * p["energy"] + 2.2 * p["tool"] + 4.0 * done + 2.0 * wake
    if p["tool"] > 0.05:   # using a tool: a fast stream runs out toward the side it is looking at
        side = np.clip((XX - S * 0.5) / (S * 0.3), 0, 1)
        uu = (sc / (90 * U) - ph * (41.0 / 17.0)) % 1.0
        dd = np.minimum(uu, 1.0 - uu)                 # wrapped, so no hard cut where the phase wraps
        stream = np.exp(-((uu - 0.5) / 0.07) ** 2) + np.exp(-(dd / 0.07) ** 2)
        tele += p["tool"] * 1.7 * side * cv2.GaussianBlur(stream.astype(np.float32), (0, 0), 1.0 * U)
    tele = tele * (1 - 0.9 * remap(PL["sphere"], mx, my))              # pulses stay on the neck veins and the rivers, not the head outline
    img = img + (tk * tele * mv)[..., None] * GOLD * 0.35 * np.clip(lum, 0.15, 1)[..., None]

    # --- thinking: slow scan bands climb the head lines (one when easy, two when normal, three when hard)
    eff = p["effort"]
    if eff > 0.05:
        hy0, hy1 = HEADC[1] + 8 * U, CROWN[1] + 6 * U
        band = np.zeros((S, S), np.float32)
        nb = max(1, int(round(eff)))
        for j in range(nb):
            uu = (SCAN[f] + 0.3 + j / nb) % 1.0
            yb = hy0 + (hy1 - hy0) * uu
            band += np.exp(-((YY - yb) / (7 * U)) ** 2) * math.sin(math.pi * uu) ** 0.7
        hx_, hy_ = HEADC
        ehd = ((XX - hx_) / (44 * U)) ** 2 + ((YY - hy_) / (98 * U)) ** 2
        hmask = remap(np.clip((1.0 - ehd) / 0.3, 0, 1).astype(np.float32), mx, my)
        band *= hmask * (2.4 - 0.35 * nb) * min(1.0, eff * 1.5) * (1 - 0.6 * mf)
        band *= 1 - 0.6 * smoothstep((lum - 0.75) / 0.2)       # no white blowout on the bright rim
        img = img + (1.1 * band * np.clip(lum, 0, 1) ** 0.8)[..., None] * np.array([1.0, 0.30, 0.16], np.float32)

    # --- the brightest particles twinkle (slowly)
    twk = 0.5 + 0.5 * np.sin(TAU * (twph + FLOWP[f]))
    img = img + (tw * twk * (0.18 + 0.25 * p["energy"]))[..., None] * REDL * 0.8

    # --- sound rings, faint as in the reel (listening: drawing in, speaking: spreading out)
    ringamp = 0.09 * min(1.0, abs(p["ringv"]) * 1.2) * (1 + 1.2 * vs)
    burst = []
    dt = t - T("wake")
    if 0 <= dt < 1.2:
        burst.append((80 + 280 * dt / 1.2, 2.2 * ev * (1 - dt / 1.2) ** 1.3))
    img = img + ring_layer(t, RINGP[f], ringamp, burst)[..., None] * REDL
    gb = []
    for d0 in (0.0, 0.18):                  # done: a double gold ring
        dt = t - T("success") - d0
        if 0 <= dt < 1.6:
            gb.append((72 + 190 * dt / 1.6, 1.8 * ev * (1 - dt / 1.6) ** 1.2))
    if gb:
        img = img + (ring_layer(t, 0, 0, gb) * (1 - 0.75 * np.clip(lum, 0, 1)))[..., None] * GOLD

    # --- embers off the crown, more when working hard
    img = img + embers(t, min(1.0, 0.1 + p["energy"]), n=110 + int(170 * p["energy"]))[..., None] * EMB * (0.4 + 0.6 * p["aura"])

    # --- whole-picture states
    gain = 1.0 + 0.08 * (p["bright"] - 1.0) + 0.10 * done + 0.08 * wake
    if p["dim"] > 0:
        fl = 1 - 0.36 * max(0.0, math.sin(TAU * 67 * f / N) * math.sin(TAU * 24 * f / N) + 0.3 * math.sin(TAU * 151 * f / N)) * (p["dim"] > 0.5)
        gain *= (1 - 0.12 * p["dim"]) * fl
    img = img * gain
    if extra is not None:
        img = img + extra
    if flash > 0:
        img = img + flash * np.array([1.0, 0.5, 0.35], np.float32)
    return np.clip(tone(img) * 255, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ the entrance ("Ultron, sentinel mode.")
NI = int(round(7.5 * FPS))
T_HAND = 1.5          # the entrance hands over to the loop at this loop time


def bolt_pts(x0, y0, x1, y1, rng, depth=6, rough=0.25):
    pts = [(x0, y0), (x1, y1)]
    for d in range(depth):
        new = [pts[0]]
        for (ax_, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            mxp, myp = (ax_ + bx) / 2, (ay + by) / 2
            L = math.hypot(bx - ax_, by - ay)
            nx, ny = -(by - ay) / (L + 1e-6), (bx - ax_) / (L + 1e-6)
            o = rng.normal(0, rough) * L
            new += [(mxp + nx * o, myp + ny * o), (bx, by)]
        pts = new
        rough *= 0.62
    return np.array(pts, np.float32)


def intro_frame(i):
    init()
    ti = i / FPS
    fx, fy = P2(PCX, 262)                       # the orb charges at the sternum
    # last 1.5 s: the loop itself at real speed, starting from plain idle
    tl = ti - (7.5 - T_HAND)                    # negative before the hand-over: the figure still breathes
    f = int(round(tl * FPS)) % N
    intro_w = 1 - smoothstep(max(0.0, tl) / T_HAND)
    dist = np.sqrt((XX - fx) ** 2 + ((YY - fy) * 0.8) ** 2) / S
    extra = np.zeros((S, S, 3), np.float32)
    # 1) particles stream in to the core, an orb charges and pulses (0.1 to 2.4 s)
    orb_a = smoothstep((ti - 0.1) / 0.9) * (1 - smoothstep((ti - 2.5) / 1.0))
    if orb_a > 0:
        pulse = 1 + 0.25 * math.sin(ti * 14) * smoothstep((ti - 1.0) / 0.8)
        rr = (8 + 16 * smoothstep((ti - 0.2) / 1.9)) * U * pulse
        d2 = ((XX - fx) ** 2 + (YY - fy) ** 2)
        orb = np.exp(-d2 / (2 * rr * rr)) * 1.5 + np.exp(-d2 / (2 * (rr * 3) ** 2)) * 0.14
        extra += (orb * orb_a)[..., None] * np.array([1.0, 0.55, 0.3], np.float32)
        rng = np.random.default_rng(11)
        n = 600
        ang = rng.random(n) * TAU
        r0 = (0.25 + 0.5 * rng.random(n)) * S
        t0 = -0.3 + 2.2 * rng.random(n)
        kk = np.clip((ti - t0) / 0.8, 0, 1)
        r = r0 * (1 - kk ** 1.6)
        vis = (kk > 0) & (kk < 1)
        x = fx + np.cos(ang + kk * 1.2) * r
        y = fy + np.sin(ang + kk * 1.2) * r
        buf = np.zeros((S, S), np.float32)
        ok = vis & (x >= 0) & (x < S) & (y >= 0) & (y < S)
        kk2 = np.clip(kk - 0.06, 0, 1)
        r2 = r0 * (1 - kk2 ** 1.6)
        x2 = fx + np.cos(ang + kk2 * 1.2) * r2
        y2 = fy + np.sin(ang + kk2 * 1.2) * r2
        for j_ in np.nonzero(ok)[0]:
            cv2.line(buf, (int(x[j_] * 16), int(y[j_] * 16)), (int(x2[j_] * 16), int(y2[j_] * 16)), 1.0,
                     max(1, int(1.3 * U)), cv2.LINE_AA, 4)
        buf = cv2.GaussianBlur(buf, (0, 0), 0.6 * U) * 2.2 + cv2.GaussianBlur(buf, (0, 0), 2.5 * U) * 0.8
        extra += buf[..., None] * np.array([1.0, 0.35, 0.2], np.float32) * min(1.0, orb_a * 1.5)
    # 2) the flash (2.3 s), then the lines draw themselves out from the core, glowing at the front,
    #    and only light up fully once drawn (2.4 to 5.2 s)
    R = 0.02 + 0.66 * np.clip((ti - 2.35) / 2.9, 0, 1) ** 0.85
    q = R - dist
    rv = smoothstep(q / 0.07) if ti < 5.4 else None
    bright = (0.35 + 0.65 * smoothstep(q / 0.16)) if ti < 5.6 else None
    if 2.35 <= ti < 5.4:
        front = np.exp(-(q / 0.03) ** 2) * np.clip(PL["lum"], 0, 1) ** 2.4
        extra += front[..., None] * np.array([1.0, 0.45, 0.28], np.float32) * 0.5
    # 3) lightning from the core to the shoulders and the crown while it draws (2.3 to 4.3 s)
    STRIKES = (2.32, 2.62, 2.98, 3.34, 3.72)
    for k_, ts in enumerate(STRIKES):
        dt_ = ti - ts
        if 0 <= dt_ < 0.17:
            lb = np.zeros((S, S), np.float32)
            rng = np.random.default_rng(100 + k_)
            targets = [P2(PCX - 150, 300), P2(PCX + 150, 300), P2(PCX, 40), P2(PCX - 70, 240), P2(PCX + 70, 240),
                       P2(PCX - 170, 200), P2(PCX + 170, 200)]
            for (tx, ty) in rng.permutation(targets)[:3]:
                pts = bolt_pts(fx, fy, tx, ty, rng)
                cv2.polylines(lb, [(pts * 16).astype(np.int32)], False, 1.0, max(1, int(1.6 * U)), cv2.LINE_AA, 4)
                for _ in range(2):                                  # side branches
                    j0 = rng.integers(len(pts) // 4, 3 * len(pts) // 4)
                    bx0, by0 = pts[j0]
                    ang_ = math.atan2(ty - fy, tx - fx) + rng.choice([-1, 1]) * rng.uniform(0.4, 0.9)
                    L_ = math.hypot(tx - fx, ty - fy) * rng.uniform(0.2, 0.35)
                    bp = bolt_pts(bx0, by0, bx0 + math.cos(ang_) * L_, by0 + math.sin(ang_) * L_, rng, depth=4)
                    cv2.polylines(lb, [(bp * 16).astype(np.int32)], False, 0.6, max(1, int(1.0 * U)), cv2.LINE_AA, 4)
            a = math.exp(-dt_ / 0.06)
            core_ = cv2.GaussianBlur(lb, (0, 0), 0.5 * U)
            glow_ = cv2.GaussianBlur(lb, (0, 0), 6 * U)
            extra += core_[..., None] * np.array([1.0, 0.92, 0.75], np.float32) * a * 1.6
            extra += glow_[..., None] * np.array([1.0, 0.45, 0.2], np.float32) * a * 1.4
    # 4) the halo ring floods out across the screen (4.6 to 6.0 s)
    if 4.1 <= ti < 5.9:
        dt = (ti - 4.1) / 1.8
        rr = (68 + 380 * dt ** 0.9) * U
        hx, hy = HEADC
        d = np.sqrt((XX - hx) ** 2 + ((YY - hy) / 1.15) ** 2)
        ring = np.exp(-((d - rr) / (2.0 * U * (1 + 2 * dt))) ** 2) * 1.1 + np.exp(-((d - rr) / (13 * U)) ** 2) * 0.28
        ring = ring * (1 - dt) ** 1.2 * (1 - 0.85 * PL["mh"])
        extra += ring[..., None] * np.array([1.0, 0.25, 0.15], np.float32)
    fl_ = 0.9 * math.exp(-max(0.0, ti - 2.3) / 0.14) * smoothstep((ti - 2.15) / 0.15)
    if fl_ > 0.003:
        d2 = ((XX - fx) ** 2 + (YY - fy) ** 2) / (S * S)
        extra += (fl_ * np.exp(-d2 / (2 * 0.16 ** 2)))[..., None] * np.array([1.0, 0.55, 0.35], np.float32)
    flash = 0.0
    # 5) the face ignites on its own beat once the halo has gone out (5.5 s)
    face_mul = 0.35 + 0.15 * smoothstep((ti - 2.4) / 2.5) + 0.5 * smoothstep((ti - 4.7) / 0.9) \
        + 0.35 * pulse_after(ti, 5.0, 0.6, 0.7, 2.0) * (1 + 0.15 * math.sin(max(0.0, ti - 5.0) * 9))
    img = compose(f, t=tl if tl >= 0 else TOTAL + tl, reveal=rv, face_mul=face_mul, extra=extra, flash=flash, intro_w=intro_w, brighten=bright)
    if ti < 0.6:
        img = (img.astype(np.float32) * smoothstep(ti / 0.6) * 0.9 + img * 0.1).astype(np.uint8)
    return img


def label(img, text):
    if os.environ.get("HUD", "1") == "0" or not text:
        return img
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        sc_ = img.shape[0] / 1080
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(11, int(17 * sc_)))
    except Exception:
        fnt = ImageFont.load_default()
    sc_ = img.shape[0] / 1080
    d.text((int(22 * sc_), int(img.shape[0] - 36 * sc_)), text, fill=(255, 130, 100), font=fnt)
    return np.array(im)



# =====================================================================================================
# REACTIONS v2: the head moves as one solid piece on the neck (no rippling or sliding of the picture), nods
# follow human timing, and the jaw, the mouth line and the face glow all follow one speech track.
# =====================================================================================================
def _syl_track_old(sylls, fps=FPS):
    """sylls: (onset s, amplitude, length s). Returns a per-frame loudness envelope (fast attack, softer
    release, like a voice meter) sampled at fps over the loop."""
    tt = np.arange(N) / fps
    env = np.zeros(N)
    for t0, a, d in sylls:
        x = tt - t0
        att = np.clip(x / 0.045, 0, 1)
        body = np.where(x < d, 1.0, np.exp(-(x - d) / 0.07))
        env = np.maximum(env, a * att * body * (x >= 0))
    return env


def _syl_track(sylls, fps=FPS):
    """Each syllable is one open-and-close of the mouth: a quick rise and a fall that ends before the next
    syllable starts, so the mouth closes between syllables."""
    tt = np.arange(N) / fps
    env = np.zeros(N)
    srt = sorted(sylls)
    for n, (t0, a, d) in enumerate(srt):
        nxt = srt[n + 1][0] if n + 1 < len(srt) else t0 + 1.0
        L = min(d + 0.06, 0.85 * (nxt - t0))
        x = (tt - (t0 - 0.067)) / L
        m = (x >= 0) & (x < 1)
        bump = np.clip(np.where(x < 0.3, np.sin(np.pi * 0.5 * x / 0.3), np.cos(np.pi * 0.5 * (x - 0.3) / 0.7)), 0, 1) ** 1.2
        env = np.maximum(env, a * np.where(m, np.clip(bump, 0, 1), 0))
    return env


_ts = T("speak") + 0.40
SYLLS = [  # "Done, sir.  It's four thousand ninety-six."
    (_ts + 0.20, 1.00, 0.24), (_ts + 0.50, 0.75, 0.26),
    (_ts + 1.05, 0.55, 0.12), (_ts + 1.24, 1.00, 0.20), (_ts + 1.48, 0.80, 0.16), (_ts + 1.68, 0.70, 0.18),
    (_ts + 1.93, 0.90, 0.18), (_ts + 2.14, 0.62, 0.14), (_ts + 2.36, 1.00, 0.34)]
SYLLS += [(T("wake") + 0.55, 0.80, 0.26)]                                  # "Yes?"
SYLLS += [(T("success") + 0.55, 0.85, 0.20), (T("success") + 0.80, 0.70, 0.26)]   # "All set."
_raw = _syl_track(SYLLS)
SPEECH_ENV = _raw.copy()
# the jaw follows the voice a few hundredths of a second late and smoother (muscle, not light)
JAW = np.zeros(N)
_j = 0.0
for _f in range(N):
    tgt = _raw[_f]
    _j += (tgt - _j) * (0.92 if tgt > _j else 0.65)
    JAW[_f] = _j


def nod2(t, t0, amp, dur=0.5):
    """A human nod: the head drops fairly quickly, comes back up a little slower, and settles with a tiny
    overshoot. Negative pitch is down."""
    x = (t - t0) / dur
    if not (0 <= x < 1.25):
        return 0.0
    if x < 1:
        xw = x ** 0.75
        v = -amp * math.sin(math.pi * xw) ** 2
        return v
    return 0.0


NODS2 = [
    # listening: a slow "mm-hm" double nod, then a single acknowledging nod
    (T("listen") + 0.95, 0.10, 0.38), (T("listen") + 1.30, 0.07, 0.36), (T("listen") + 2.15, 0.09, 0.45),
    # thinking easy: a small "got it" nod as it finishes
    (T("easy") + 1.55, 0.07, 0.45),
    # speaking: nods land on the stressed words, starting just before them
    (_ts + 0.15, 0.08, 0.45),            # "Done"
    (_ts + 1.19, 0.06, 0.40),            # "four"
    (_ts + 2.31, 0.07, 0.45),            # "six"
    # done: a firm nod and a smaller second one
    (T("success") + 0.04, 0.17, 0.48), (T("success") + 0.52, 0.05, 0.40),
]
_G["jaw"] = 0.0
_G["tx"] = 0.0
P["listen"] = P["listen"][:14] + [-0.05] + P["listen"][15:]
P["success"] = P["success"][:14] + [0.02] + P["success"][15:]
P["speak"] = P["speak"][:15] + [-0.01] + P["speak"][16:]
P["success"] = P["success"][:13] + [0.0, 0.03, 0.0] + P["success"][16:]
TL = [params_at(f / FPS) for f in range(N)]


def spring_pose():
    """Faster, better-damped head moves: a turn or tilt takes about half a second and settles without
    swinging past."""
    keys = ["yaw", "pitch", "roll", "lean"]
    tgt = np.array([[p[k] for k in keys] for p in TL])
    w0, z = TAU * 1.9, 0.9
    x = tgt[-1].copy()
    v = np.zeros(4)
    out = np.zeros_like(tgt)
    for rep_ in range(2):
        for f_ in range(N):
            a_ = w0 * w0 * (tgt[f_] - x) - 2 * z * w0 * v
            v += a_ / FPS
            x += v / FPS
            out[f_] = x
    return out


POSE = spring_pose()
YAWV = np.gradient(POSE[:, 0]) * FPS


def gestures(f, t):
    th = TAU * f / N
    yaw, pitch, roll, lean = POSE[f]
    calm = 1 - 0.6 * TL[f]["energy"]
    yaw += calm * (0.02 * math.sin(th * 3 + 0.4) + 0.012 * math.sin(th * 7 + 1.3))
    pitch += calm * 0.012 * math.sin(th * 5 + 2.0)
    roll += calm * 0.010 * math.sin(th * 4 + 0.7)
    for t0, amp, dur in NODS2:
        pitch += nod2(t, t0, amp, dur)
    pitch -= 0.05 * min(1.0, abs(YAWV[f]))          # a turn follows a slight downward arc
    _G["yaw_lead"] = POSE[(f + 3) % N][0] - POSE[f][0]   # the face lines lead the outline a little
    # while speaking the head lives a little with the voice: a hint of lift on loud syllables
    e = TL[f]["effort"]
    if e > 2.0:
        k = (e - 2.0)
        yaw += k * 0.012 * math.sin(t * 4.1)
        pitch += k * 0.008 * math.sin(t * 2.9 + 1)
    tw_ = t - T("wake")                     # wake: the head lifts as the ring goes out
    if 0 <= tw_ < 1.4:
        pitch += 0.13 * math.sin(math.pi * min(1.0, tw_ / 1.4)) ** 0.8
    # error: a clean "no" shake, 2.5 swings at about 3 per second, then the head settles a little low
    te = t - T("error") - 0.35
    _G["shake"] = 0.0
    if 0 <= te < 1.2:
        env_ = math.exp(-te / 0.55) * float(smoothstep(te / 0.08))
        _G["shake"] = 8.0 * math.sin(TAU * 3.0 * te) * env_
        roll += 0.03 * math.sin(TAU * 3.0 * te) * env_
    return yaw, pitch, roll, lean, 0.0


def warp_maps(yaw, pitch, roll, lean, breath, vs, t, flowph, glitch):
    """Backward map. The head (mask mh) moves as one rigid piece around the top of the neck; the neck
    strands stretch to follow; shoulders and chest only breathe."""
    mh, body, sph = PL["mh"], PL["body"], PL["sphere"]
    X, Y = XX, YY
    sx, sy = X.copy(), Y.copy()
    sc = 1 + 0.0055 * breath + 0.05 * lean
    bx, by = S * 0.5, S * 1.02
    k = np.maximum(body, mh)
    sc = 1 + 0.0055 * breath
    sx = bx + (sx - bx) / (1 + (sc - 1) * k)
    sy = by + (sy - by) / (1 + (sc - 1) * k)
    # rigid head transform (forward): rotate by roll about the pivot, scale y a touch when it nods down
    # (the face foreshortens), then translate. Its inverse is applied, weighted by mh.
    px, py = P2(PCX, 246)
    py_s = P2(PCX, 60)[1]                    # vertical stretch is anchored near the crown
    th = -roll * 0.55
    tx = -(yaw * 9.0 + _G["shake"]) * U
    J = -pitch * 44.0 * U                     # how far the chin travels; the crown travels 45% of it
    ty = 0.45 * J
    syc = 1.0 + 0.55 * J / (175.0 * U)
    sxc = 1.0 - 0.05 * abs(yaw)
    qx, qy = sx - px - tx, sy - py - ty
    c, s_ = math.cos(th), math.sin(th)
    rx = c * qx + s_ * qy
    ry = -s_ * qx + c * qy
    rx = rx / sxc
    ry = (ry + py - py_s) / syc - (py - py_s)
    hx, hy = px + rx, py + ry
    hx_c = HEADC[0] + tx
    _G["tx"], _G["ty"] = tx, ty
    sx = sx + (hx - sx) * mh
    sy = sy + (hy - sy) * mh
    # the face lines drift a little over the dome when it nods or turns (depth), smoothly, inside the face
    sy = sy + pitch * 6.0 * U * sph
    # a turn: the face lines drift sideways most in the middle of the face and not at all at the rim, so
    # they bunch up on the side it turns toward
    wyw = np.clip(1 - ((X - hx_c) / (58 * U)) ** 2, 0, 1) * sph
    sx = sx + (yaw + 1.5 * _G.get("yaw_lead", 0.0)) * 9.0 * U * wyw
    # speaking: the lower face (mouth line to chin) drops as one piece; lines above it stay put
    jaw = _G.get("jaw", 0.0)
    if jaw > 1e-3:
        fx, fy = FACEC
        dxm = (X - fx) / U
        ym = fy + 9 * U + 0.4 * ty
        chin = P2(PCX, 228)[1] + ty
        wj = smoothstep((Y - ym) / (6 * U)) * smoothstep((chin + 26 * U - Y) / (26 * U)) * smoothstep((44 - np.abs(dxm)) / 12)
        sy = sy - jaw * 4.8 * U * wj
    n1, n2, n3, n4 = PL["noise"]
    a = 0.30 * U * (1 - 0.85 * mh)
    sx = sx + a * (n1 * math.cos(flowph) + n2 * math.sin(flowph))
    sy = sy + a * (n3 * math.cos(flowph) + n4 * math.sin(flowph))
    if glitch > 0.15:
        rng = np.random.default_rng(int(t * 30))
        for _ in range(6):
            y0 = rng.uniform(0.15, 0.85) * S
            hgt = rng.uniform(3, 14) * U
            off = rng.uniform(-1, 1) * 16 * U * glitch
            sx = sx + ((Y > y0) & (Y < y0 + hgt)) * off
    return sx.astype(np.float32), sy.astype(np.float32)


def crop_out(img):
    os_ = int(os.environ.get("OUTS", "0")) or S
    if os_ >= S:
        return img
    x0 = (S - os_) // 2
    y0 = int(round((S - os_) * 0.15))   # the square was built for a 1.12x crop
    return np.ascontiguousarray(img[y0:y0 + os_, x0:x0 + os_])


def loop_job(f):
    img = crop_out(compose(f))
    img = label(img, "SENTINEL MODE  ·  " + STATES[TL[f]["i"]][1])
    cv2.imwrite(os.path.join(OUT, "f%04d.png" % f), img[..., ::-1])


def intro_job(i):
    img = crop_out(intro_frame(i))
    ti = i / FPS
    img = label(img, "SENTINEL MODE  ·  ENGAGING" if ti < 6.0 else "SENTINEL MODE  ·  " + STATES[0][1])
    cv2.imwrite(os.path.join(OUT, "i%04d.png" % i), img[..., ::-1])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    only = os.environ.get("ONLY")
    mode = os.environ.get("MODE", "loop")
    if mode == "intro":
        jobs = [int(x) for x in only.split(",")] if only else list(range(NI))
        fn = intro_job
    else:
        jobs = [int(x) for x in only.split(",")] if only else list(range(N))
        fn = loop_job
    with Pool(4) as pool:
        pool.map(fn, jobs, chunksize=4)
