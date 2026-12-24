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


