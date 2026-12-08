import os
import sys
import time
import cv2
import numpy

# cv2 is only used for imread / imwrite, drawing (circle, polylines, putText, fillPoly),
# cleaning up the ground truth mask (connectedComponentsWithStats) and the VideoWriter.
# grayscale, blur, sobel, the initial contour, the energies and the greedy search are by hand.

TEST_DIR    = "test_img"
RESULT_DIR  = "result_img"
DEBUG_DIR   = "debug_img"       # extra pictures for the report, only made with --debug
PAD_MODE    = "edge"

# parameters per image
#   gauss_k / gauss_sigma   : gaussian kernel size and standard deviation (Q1)
#   n_points                : number of contour points (Q2)
#   margin                  : gap in px between the object and the initial ellipse (Q2)
#   win                     : search window is (2*win+1) x (2*win+1) around each point (Q3)
#   alpha / beta / gamma    : weights of Econt / Ecurv / Eimg (Q3)
#   gt_thresh               : gray < gt_thresh is the object in the ground truth mask (Q4)
PARAMS = {
    "img1": dict(gauss_k=5, gauss_sigma=1.4, n_points=200, margin=20, win=2,
                 alpha=1.0, beta=0.5, gamma=2.5, gt_thresh=220),
    "img2": dict(gauss_k=7, gauss_sigma=2.0, n_points=300, margin=20, win=2,
                 alpha=1.0, beta=0.3, gamma=2.5, gt_thresh=253),
    "img3": dict(gauss_k=7, gauss_sigma=2.0, n_points=300, margin=20, win=1,
                 alpha=1.0, beta=0.5, gamma=1.5, gt_thresh=200),
}

MAX_ITERATION   = 1000
CONV_THRESH     = 5e-4  # stop when the lowest total energy improves by less than 0.05% ...
CONV_PATIENCE   = 10    # ... for 10 iterations in a row
SEARCH_THRESH   = 1e-6  # inner loop early stop from the slide's pseudo code
IMG_FLOOR       = 0.05  # min (max - min) of |grad| in a window, as a fraction of the image's max
EDGE_FRAC       = 0.1   # |grad| above 10% of the max counts as "object" when placing the init
BG_GRAY         = 252   # gt mask: a hole whose mean gray is >= this is background, not a highlight
VIDEO_FPS       = 30


# Q1
def grayify(img):
    # same formula as hw1 (ITU-R BT.601), cv2 gives B, G, R order
    b = img[:, :, 0].astype(numpy.float64)
    g = img[:, :, 1].astype(numpy.float64)
    r = img[:, :, 2].astype(numpy.float64)

    return 0.299*r + 0.587*g + 0.114*b

def gaussian_kernel(k, sigma):
    ax = numpy.arange(k) - k // 2
    xx, yy = numpy.meshgrid(ax, ax)
    kernel = (1 / (2 * numpy.pi * sigma**2)) * numpy.exp(-(xx**2 + yy**2) / (2 * sigma**2))

    # the raw formula only sums to ~1 for big kernels, so normalise it or the image gets darker
    return kernel / kernel.sum()

def conv(img, kernel):
    # hw2/hw3 shift-and-add: for each kernel cell, shift the whole image and add it in stride 1, padding k//2 so the output is the same size as the input
    kh, kw = kernel.shape
    padded = numpy.pad(img.astype(numpy.float64), ((kh // 2, kh // 2), (kw // 2, kw // 2)),
                       mode=PAD_MODE)
    h, w = img.shape
    out = numpy.zeros((h, w))

    for m in range(kh):
        for n in range(kw):
            out += padded[m : m + h, n : n + w] * kernel[m, n]

    return out

SOBEL_X = numpy.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=numpy.float64)
SOBEL_Y = numpy.array([[-1, -2, -1],
                       [ 0,  0,  0],
                       [ 1,  2,  1]], dtype=numpy.float64)

def sobel(img):
    gx = conv(img, SOBEL_X)
    gy = conv(img, SOBEL_Y)

    return gx, gy, numpy.sqrt(gx**2 + gy**2)

def to_uint8(img):
    return numpy.clip(numpy.round(img), 0, 255).astype(numpy.uint8)


# Q2
def init_contour(mag, n_points, margin):
    # every pixel with a strong gradient belongs to the object (the background is flat white)
    h, w = mag.shape
    ys, xs = numpy.nonzero(mag > EDGE_FRAC * mag.max())

    # bounding box of those pixels -> centre and half-size
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    rx, ry = (xs.max() - xs.min()) / 2, (ys.max() - ys.min()) / 2

    # an ellipse with the box's aspect ratio, scaled up just enough that every object pixel is inside it, plus a margin. the scale is the biggest "ellipse radius" of any pixel
    s = numpy.sqrt(((xs - cx) / rx)**2 + ((ys - cy) / ry)**2).max()
    a, b = s * rx + margin, s * ry + margin

    # n points spread evenly around it (clockwise in image coordinates), kept inside the image
    t = numpy.arange(n_points) * 2 * numpy.pi / n_points
    px = numpy.clip(numpy.round(cx + a * numpy.cos(t)), 0, w - 1)
    py = numpy.clip(numpy.round(cy + b * numpy.sin(t)), 0, h - 1)

    return numpy.stack([px, py], axis=1).astype(numpy.int64)


# Q3
def window_offsets(win):
    # every (dx, dy) in the search window, the current position first and then outwards, so the inner early stop only cuts off candidates that are further away
    offs = [(dx, dy) for dy in range(-win, win + 1) for dx in range(-win, win + 1)]
    offs.sort(key=lambda o: (o[0]**2 + o[1]**2, o[1], o[0]))

    return numpy.array(offs, dtype=numpy.int64)

def normalise(e, floor=1e-9):
    # williams & shah: scale each energy term to 0..1 inside the search window, otherwise the term with the biggest raw numbers would always win
    lo, hi = e.min(), e.max()
    return (e - lo) / max(hi - lo, floor)

def point_energy(cand, prev, nxt, mag, p, img_floor):
    # energy of every candidate position for one point, each term scaled to 0..1 in the window
    e_cont = numpy.sum((cand - prev)**2, axis=1)                    # ||p_i - p_i-1||^2
    e_curv = numpy.sum((prev - 2*cand + nxt)**2, axis=1)            # ||p_i-1 - 2p_i + p_i+1||^2
    e_img  = -mag[cand[:, 1], cand[:, 0]]                           # -||grad I||

    return (p["alpha"] * normalise(e_cont) + p["beta"] * normalise(e_curv)
            + p["gamma"] * normalise(e_img, img_floor))

def active_contour_step(pts, mag, offsets, p, img_floor):
    # one pass of the greedy algorithm over all points (ACTIVE_CONTOUR() on the slide)
    h, w = mag.shape
    n = len(pts)
    moved = 0

    for i in range(n):
        prev, nxt = pts[i - 1], pts[(i + 1) % n]
        cand = pts[i] + offsets
        cand[:, 0] = numpy.clip(cand[:, 0], 0, w - 1)
        cand[:, 1] = numpy.clip(cand[:, 1], 0, h - 1)

        e_total = point_energy(cand, prev, nxt, mag, p, img_floor)

        e_min, best = numpy.inf, 0
        for k in range(len(cand)):
            if e_total[k] < e_min:
                if e_min - e_total[k] < SEARCH_THRESH:
                    break
                e_min, best = e_total[k], k

        if best != 0 and not numpy.array_equal(cand[best], pts[i]):
            pts[i] = cand[best]
            moved += 1

    return moved

def respace(pts):
    # Econt pulls every point towards the one before it, so over time the points slide along the contour and bunch up
    n = len(pts)
    loop = numpy.vstack([pts, pts[:1]]).astype(numpy.float64)
    seg = numpy.linalg.norm(numpy.diff(loop, axis=0), axis=1)
    arc = numpy.concatenate([[0], numpy.cumsum(seg)])
    target = numpy.arange(n) * arc[-1] / n

    out = numpy.zeros((n, 2))
    j = 0
    for k, t in enumerate(target):
        while arc[j + 1] < t:
            j += 1
        f = (t - arc[j]) / max(seg[j], 1e-9)
        out[k] = loop[j] + f * (loop[j + 1] - loop[j])

    return numpy.round(out).astype(numpy.int64)

def total_energy(pts, mag, p, scale):
    # energy of the whole contour, used for the stopping rule. the shape terms are divided by the initial spacing^2 and the image term by the max gradient, so all three are ~0..1 per point
    prev = numpy.roll(pts, 1, axis=0)
    nxt = numpy.roll(pts, -1, axis=0)
    e_cont = numpy.sum((pts - prev)**2, axis=1) / scale
    e_curv = numpy.sum((prev - 2*pts + nxt)**2, axis=1) / scale
    e_img = -mag[pts[:, 1], pts[:, 0]] / mag.max()

    return float(numpy.sum(p["alpha"] * e_cont + p["beta"] * e_curv + p["gamma"] * e_img))

def active_contour(pts, mag, p, on_frame=None):
    pts = pts.copy()
    offsets = window_offsets(p["win"])
    img_floor = IMG_FLOOR * mag.max()
    spacing = numpy.mean(numpy.linalg.norm(pts - numpy.roll(pts, 1, axis=0), axis=1))
    scale = spacing**2

    energy = [total_energy(pts, mag, p, scale)]
    if on_frame:
        on_frame(pts, 0)

    best = energy[0]
    calm = 0
    it = 0
    t0 = time.perf_counter()
    for it in range(1, MAX_ITERATION + 1):
        moved = active_contour_step(pts, mag, offsets, p, img_floor)
        pts = respace(pts)
        energy.append(total_energy(pts, mag, p, scale))
        if on_frame:
            on_frame(pts, it)

        if best - energy[-1] > CONV_THRESH * abs(best):
            calm = 0
        else:
            calm += 1
        best = min(best, energy[-1])
        if calm >= CONV_PATIENCE or moved == 0:
            break

    return pts, it, energy, time.perf_counter() - t0


# Q4
def gt_mask(gray, thresh):
    # threshold: the background is white, the object is darker
    obj = (gray < thresh).astype(numpy.uint8)

    # keep only the biggest blob (drops specks / shadow bits that arent touching the object)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(obj, connectivity=8)
    biggest = 1 + numpy.argmax(stats[1:, cv2.CC_STAT_AREA])
    obj = (lab == biggest).astype(numpy.uint8)

    # fill the holes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - obj, connectivity=4)
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        touches_border = x == 0 or y == 0 or x + w == gray.shape[1] or y + h == gray.shape[0]
        if not touches_border and gray[lab == k].mean() < BG_GRAY:
            obj[lab == k] = 1

    return obj * 255

def contour_mask(pts, shape):
    m = numpy.zeros(shape, dtype=numpy.uint8)
    cv2.fillPoly(m, [pts.astype(numpy.int32).reshape(-1, 1, 2)], 255)

    return m

def dice(gt, pred):
    a = gt > 0
    b = pred > 0
    overlap = numpy.sum(a * b)

    return 2 * overlap / (numpy.sum(a) + numpy.sum(b))

def draw_contour(img, pts, it=None):
    out = img.copy()
    poly = pts.astype(numpy.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [poly], True, (255, 0, 0), 1, cv2.LINE_AA)       # blue lines
    for x, y in pts:
        cv2.circle(out, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)  # red points
    if it is not None:
        cv2.putText(out, f"iteration {it}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 0), 2, cv2.LINE_AA)

    return out


# main
def run(name, debug=False):
    p = PARAMS[name]
    img = cv2.imread(os.path.join(TEST_DIR, name + ".jpg"), cv2.IMREAD_COLOR)

    # Q1: grayscale -> gaussian blur -> sobel magnitude
    gray = grayify(img)
    blurred = conv(gray, gaussian_kernel(p["gauss_k"], p["gauss_sigma"]))
    gx, gy, mag = sobel(blurred)
    cv2.imwrite(os.path.join(RESULT_DIR, name + "_q1.png"), to_uint8(mag / mag.max() * 255))

    # Q2: initial contour
    init = init_contour(mag, p["n_points"], p["margin"])
    cv2.imwrite(os.path.join(RESULT_DIR, name + "_q2.png"), draw_contour(img, init))

    # Q3 + Q4: active contour, every iteration is a video frame
    h, w = gray.shape
    video = cv2.VideoWriter(os.path.join(RESULT_DIR, name + "_q4.avi"),
                            cv2.VideoWriter_fourcc(*"XVID"), VIDEO_FPS, (w, h))
    final, iters, energy, secs = active_contour(
        init, mag, p, on_frame=lambda pts, it: video.write(draw_contour(img, pts, it)))
    for _ in range(VIDEO_FPS):      # hold the last frame for a second
        video.write(draw_contour(img, final, iters))
    video.release()
    cv2.imwrite(os.path.join(RESULT_DIR, name + "_q3.png"), draw_contour(img, final))

    gt = gt_mask(gray, p["gt_thresh"])
    pred = contour_mask(final, gray.shape)
    dsc = dice(gt, pred)

    print(f"{name}: {iters} iterations, {secs:.1f} s, DSC = {dsc:.4f}, "
          f"energy {energy[0]:.2f} -> {energy[-1]:.2f}")

    if debug:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(DEBUG_DIR, name + "_gt_mask.png"), gt)
        cv2.imwrite(os.path.join(DEBUG_DIR, name + "_contour_mask.png"), pred)
        # overlap picture: white = both, green = only gt (missed), red = only contour (extra)
        both = numpy.zeros(img.shape, dtype=numpy.uint8)
        both[(gt > 0) & (pred > 0)] = (255, 255, 255)
        both[(gt > 0) & (pred == 0)] = (0, 200, 0)
        both[(gt == 0) & (pred > 0)] = (0, 0, 255)
        cv2.imwrite(os.path.join(DEBUG_DIR, name + "_overlap.png"), both)
        with open(os.path.join(DEBUG_DIR, name + "_energy.txt"), "w") as f:
            f.write("\n".join(f"{e:.4f}" for e in energy))

    return dict(iters=iters, dsc=dsc, secs=secs, energy=energy)

if __name__ == "__main__":
    # run from anywhere, paths are relative to this file
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(RESULT_DIR, exist_ok=True)
    debug = "--debug" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["img1", "img2", "img3"]

    for name in names:
        run(name, debug)
