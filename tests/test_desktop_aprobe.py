"""Temporary: which way of drawing the orb shows up on macOS?"""

import base64
import os
import subprocess
import sys

import pytest

if sys.platform != "darwin" or not os.environ.get("GITHUB_ACTIONS"):
    pytest.skip("probe", allow_module_level=True)

CODE = """
import io, sys, tkinter as tk, subprocess, base64
from PIL import Image, ImageTk
from ultron import ultron_desktop as d
root = tk.Tk(); root.withdraw()
print("TK", root.tk.call("info", "patchlevel"), Image.__version__ if hasattr(Image, "__version__") else "")
fr = d.orb_frames("idle", 96)
print("FRAMES", len(fr), fr[0].getpixel((48, 48)))
back = tk.Toplevel(root); back.overrideredirect(True); back.configure(bg="#5070a0"); back.geometry("760x140+100+100"); root.update()
keep = []; wins = []
def win(i, transp, bg):
    w = tk.Toplevel(root); w.overrideredirect(True)
    w.attributes("-topmost", True)
    if transp: w.attributes("-transparent", True)
    w.configure(bg=bg); w.geometry(f"96x125+{110 + 120 * i}+107"); wins.append(w); return w
def native(f):
    b = io.BytesIO(); f.save(b, "PNG"); return tk.PhotoImage(data=base64.b64encode(b.getvalue()), master=root)
T = "systemTransparent"
kinds = [("canvas", True, T, ImageTk.PhotoImage), ("canvas", True, T, native), ("label", True, T, ImageTk.PhotoImage), ("label", True, T, native), ("canvas", False, "#000000", ImageTk.PhotoImage), ("canvas-new", True, T, ImageTk.PhotoImage)]
anim = []
for i, (k, t, bg, mk) in enumerate(kinds):
    w = win(i, t, bg); ims = [mk(f) for f in fr[:12]]; keep.append(ims)
    if k == "label":
        l = tk.Label(w, bg=bg, bd=0, highlightthickness=0, image=ims[0]); l.pack()
        anim.append(lambda n, l=l, ims=ims: l.configure(image=ims[n % 12]))
    else:
        c = tk.Canvas(w, width=96, height=125, bg=bg, highlightthickness=0, bd=0); c.pack()
        it = c.create_image(0, 0, anchor="nw")
        c.create_text(48, 110, text="ULTRON", fill="#ff3b2e")
        if k == "canvas-new":
            def go(n, c=c, ims=ims):
                c.delete("orb"); c.create_image(0, 0, anchor="nw", image=ims[n % 12], tags="orb")
            anim.append(go)
        else:
            anim.append(lambda n, c=c, it=it, ims=ims: c.itemconfigure(it, image=ims[n % 12]))
n = 0
def tick():
    global n
    n += 1
    for a in anim: a(n)
    wins[1].attributes("-topmost", True, "-alpha", 0.9)
    if n == 50:
        subprocess.run(["/usr/sbin/screencapture", "-x", "-R", "100,100,760,140", sys.argv[1]])
        root.destroy(); return
    root.after(70, tick)
for w in wins: w.lift()
tick(); root.mainloop()
"""


def test_probe(tmp_path, capsys):
    png = tmp_path / "p.png"
    r = subprocess.run(
        [sys.executable, "-c", CODE, str(png)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    with capsys.disabled():
        print("\nPROBE", r.stdout, r.stderr[-3000:])
        print("\nPICTURE probe", base64.b64encode(png.read_bytes()).decode())
