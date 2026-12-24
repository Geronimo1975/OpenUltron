import numpy as np, cv2, os
QY1 = float(os.environ.get("QY1", "2150"))
QSH = os.environ.get("QSH", "1") == "1"

def quilt_sides(full, im, padx, cL, cR, k, seed=7):
    """Rebuild the widened outer strips from real patches of his own mountains and sky (crisp particles and
    ridges), chosen to match the widened picture's shapes, so nothing is stretched or smeared."""
    rng = np.random.default_rng(seed)
    h, side = full.shape[:2]
    w = im.shape[1]
    B, F = int(64 * k), int(12 * k)          # patch size, feather width
    ST = B - F
    ds = 4
    def guide(a):
        return cv2.GaussianBlur(a, (0, 0), 3.0 * k)
    gt = guide(full)
    gs = guide(im)
    # candidate pool: his outer columns on both sides, rows of the mountains and sky beside the head
    y0s, y1s = int(250 * k), int(QY1 * k)
    cand = []
    step = int(8 * k)
    xmax = int(cL - 30 * k)
    for x in list(range(0, xmax - B, step)) + list(range(int(w - xmax), w - B, step)):
        for y in range(y0s, y1s - B, step):
            cand.append((x, y))
    cand = np.array(cand)
    def feat(a, x, y):
        p = a[y:y + B, x:x + B]
        return cv2.resize(p, (B // ds, B // ds), interpolation=cv2.INTER_AREA).reshape(-1)
    C = np.stack([feat(gs, x, y) for x, y in cand]).astype(np.float32)
    Cn = (C * C).sum(1)
    out = full.copy()
    acc = np.zeros_like(full)
    wacc = np.zeros(full.shape[:2], np.float32)
    # targets: the widened zone on each side, from the frame edge to the kept middle (plus the feather)
    ty0, ty1 = int(150 * k), int(QY1 * k)
    tgts = []
    for xs in (range(0, int(padx + cL + 60 * k), ST), range(int(padx + cR - 60 * k) - B, side, ST)):
        for x in xs:
            x = min(max(x, 0), side - B)
            for y in range(ty0, ty1, ST):
                tgts.append((x, min(y, h - B)))
    T = np.stack([feat(gt, x, y) for x, y in tgts]).astype(np.float32)
    D = Cn[None, :] - 2 * T @ C.T
    dy = (np.array(tgts)[:, 1:2] - cand[None, :, 1]) / (220.0 * k)
    D = D + D.std() * 0.6 * dy * dy
    used = np.zeros(len(cand))
    win1 = np.ones(B, np.float32)
    r = np.linspace(0, 1, F + 2)[1:-1]
    win1[:F] = 0.5 - 0.5 * np.cos(np.pi * r)
    win1[-F:] = win1[:F][::-1]
    W = win1[:, None] * win1[None, :]
    order = rng.permutation(len(tgts))
    for i in order:
        x, y = tgts[i]
        d = D[i] + used * D.std() * 0.15
        top = np.argpartition(d, 4)[:4]
        j = top[rng.integers(0, 4)]
        used[j] += 1
        sx, sy = cand[j]
        src = im[sy:sy + B, sx:sx + B]
        # keep the widened picture's broad light level, take the fine detail from his real patch
        lo_t = cv2.GaussianBlur(full[y:y + B, x:x + B], (0, 0), 14 * k)
        lo_s = cv2.GaussianBlur(src, (0, 0), 14 * k)
        p = src - lo_s + lo_t
        acc[y:y + B, x:x + B] += p * W[..., None]
        wacc[y:y + B, x:x + B] += W
    q = acc / np.maximum(wacc, 1e-4)[..., None]
    have = np.clip(wacc / 0.98, 0, 1)
    # weight: whole outer zone, fading into the kept middle and below into the widened shoulder lines
    X = np.arange(side, dtype=np.float32)
    uL = (padx + cL) - X
    uR = X - (padx + cR)
    u = np.maximum(uL, uR)
    wx = np.clip((u + 20 * k) / (90 * k), 0, 1)
    wx = wx * wx * (3 - 2 * wx)
    Y = np.arange(h, dtype=np.float32)[:, None]
    gcol = np.clip(np.where(uL > 0, cL - uL * 0.62, np.where(uR > 0, (w - 1 - cR) - uR * 0.62, 470 * k)), 0, None)
    ysh = (2010 - 0.27 * gcol) * k
    wy = np.clip((ysh[None, :] - Y) / (90 * k), 0, 1) if QSH else np.ones((h, side), np.float32)
    wy = wy * wy * (3 - 2 * wy) * np.clip((Y - ty0) / (60 * k), 0, 1)
    wq = (wx[None, :] * wy * have)[..., None]
    return out * (1 - wq) + q * wq
