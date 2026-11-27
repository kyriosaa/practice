#!/usr/bin/env python3
"""
Workflow (run each step with -h for options):

  1. extract   videos -> candidate frames: picks frames with people/vehicles in them
               (YOLO11, rare classes first), skips blurry frames and frames that show
               nothing new. candidates/_extract_samples.csv says why each frame was skipped.
  2. (you)     delete bad candidates: watermarks / overlay text / ads / titles,
               nothing to label, blurry, or too similar to another frame
  3. number    candidates -> <name>/images/<name>_0001.jpg ... + <name>/sources.csv
  4. prelabel  OPTIONAL: draft boxes with a pretrained YOLO11 (COCO) model -> <name>/labels/
     crop      OPTIONAL: cut overlay text off some numbered images; their labels are moved to match
  5. (you)     label / correct every box in your labeling tool, export as YOLO
  6. pack      tool export -> <name>/images + labels (+classes.txt) + data.yaml,
               class IDs remapped BY NAME to the assignment IDs, then check + zip
  7. check     validate a dataset folder or zip against the rubric (--preview draws boxes)

Class IDs (fixed by the assignment):
  0 person   1 car   2 truck   3 motorcycle   4 bus   5 bike

Requires:  pip install opencv-python numpy
prelabel:  pip install ultralytics
"""
import argparse
import bisect
import csv
import hashlib
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("This script needs OpenCV:  pip install opencv-python numpy")

CLASSES = ["person", "car", "truck", "motorcycle", "bus", "bike"]
ALIASES = {
    "person": 0, "persons": 0, "people": 0, "pedestrian": 0, "human": 0,
    "car": 1, "cars": 1,
    "truck": 2, "trucks": 2,
    "motorcycle": 3, "motorcycles": 3, "motorbike": 3, "motorbikes": 3,
    "bus": 4, "buses": 4,
    "bike": 5, "bikes": 5, "bicycle": 5, "bicycles": 5,
}
# COCO class id -> assignment class id
COCO_TO_OURS = {0: 0, 2: 1, 7: 2, 3: 3, 5: 4, 1: 5}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NAME_RE = re.compile(r"^[A-Za-z]+_G\d+_[A-Za-z0-9]+$")
MIN_IMAGES, MIN_BOXES, MIN_CLASS_SHARE, MIN_LONG_SIDE = 100, 350, 0.10, 1280


# ----------------------------------------------------------------- helpers
def imread(path):
    """cv2.imread that also works with non-ASCII paths on Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite_jpg(path, img, quality=95):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    Path(path).write_bytes(buf.tobytes())


def small_gray(img, width=640):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def dhash(gray):
    s = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count("1")


def norm_name(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith("_"))


def write_meta(root):
    labels = root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    yaml = "path: .\ntrain: images\nval: images\nnc: 6\nnames:\n" + \
           "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    (root / "data.yaml").write_text(yaml, encoding="utf-8")


def check_name(name):
    if not NAME_RE.match(name):
        print(f"WARNING: '{name}' does not look like WeatherType_G<group>_<StudentID> "
              f"(e.g. tornado_G10_115368074).")


# ----------------------------------------------------------------- extract
def open_video(vid, tmpdir):
    """Return a path OpenCV can decode. If OpenCV can't read the file (e.g. an AV1 .webm),
    convert a temporary copy with ffmpeg. Phone rotation is applied either way."""
    cap = cv2.VideoCapture(str(vid))
    ok = cap.isOpened() and cap.grab()
    cap.release()
    if ok:
        return str(vid)
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print(f"[skip] OpenCV can't read {vid.name}. Run  pip install imageio-ffmpeg  and try again.")
        return None
    print(f"  {vid.name}: OpenCV can't read this format directly, converting a temporary copy...")
    err = ""
    for args, ext in ((["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "16",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p"], ".mp4"),
                      (["-c:v", "mjpeg", "-q:v", "2"], ".avi")):
        conv = Path(tmpdir) / f"converted{ext}"
        r = subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(vid), *args, "-an", str(conv)],
                           capture_output=True, text=True)
        err = r.stderr.strip()
        if r.returncode == 0:
            cap = cv2.VideoCapture(str(conv))
            ok = cap.isOpened() and cap.grab()
            cap.release()
            if ok:
                return str(conv)
    print(f"[skip] could not convert {vid.name}: {err[:300]}")
    return None


def parse_crops(specs):
    """--crop x,y,w,h (every video) or --crop VIDEO=x,y,w,h (one video), repeatable."""
    crops = {}
    for spec in specs or []:
        name, _, box = spec.rpartition("=")
        try:
            crop = [int(v) for v in box.split(",")]
        except ValueError:
            crop = []
        if len(crop) != 4 or crop[2] <= 0 or crop[3] <= 0:
            sys.exit(f"--crop {spec}: use x,y,w,h or VIDEO=x,y,w,h in pixels, e.g. video6.mp4=0,0,1920,1000")
        crops[Path(name).name.lower() if name else None] = crop
    return crops


def crop_frame(frame, crop):
    if crop:
        x, y, w, h = crop
        frame = frame[y:y + h, x:x + w]
    return frame


def thumb(gray):
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)


def local_change(a, b):
    """Biggest mean difference over a 16x9 grid of cells. A car driving through an
    otherwise still frame (fixed camera) barely moves a whole-frame hash, but it lights up
    the cells it passes through."""
    d = cv2.absdiff(a, b).astype(np.float32)
    return float(cv2.resize(d, (16, 9), interpolation=cv2.INTER_AREA).max())


def box_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_value(box, weights):
    """What one detected box is worth: rarer classes more, tiny far-away objects less
    (they're hard to label and the detector flickers on them)."""
    c, x0, y0, x1, y1 = box
    return weights.get(c, 1.0) * min(1.0, math.sqrt(max(0.0, (x1 - x0) * (y1 - y0)) / 0.002))


def camera_shift(a, b):
    """How far the picture moved from thumbnail a to b, as a fraction of width/height
    (camera pans and hand shake), so boxes can be compared after undoing it."""
    (dx, dy), response = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
    if response < 0.1:          # no clear match: different scene
        return 0.0, 0.0
    return dx / a.shape[1], dy / a.shape[0]


def new_value(cand, ref, weights, shift=(0.0, 0.0), min_iou=0.3):
    """Value of cand's boxes that have no same-class box at about the same place in ref
    (after moving cand's boxes by the camera shift)."""
    dx, dy = shift
    cand = [(c, x0 + dx, y0 + dy, x1 + dx, y1 + dy) for c, x0, y0, x1, y1 in cand]
    used, new = set(), 0.0
    for box in cand:
        best, bj = min_iou, None
        for j, other in enumerate(ref):
            if j not in used and other[0] == box[0]:
                v = box_iou(box[1:], other[1:])
                if v >= best:
                    best, bj = v, j
        if bj is None:
            new += box_value(box, weights)
        else:
            used.add(bj)
    return new


def obj_summary(counts):
    return ", ".join(f"{CLASSES[k]} {counts[k]}" for k in range(6) if counts[k]) or "-"


def load_detector(a):
    if a.no_detect:
        return None
    try:
        from ultralytics import YOLO
    except ImportError:
        print("NOTE: ultralytics isn't installed, so frames are picked by how much the picture\n"
              "      changes, not by what's in them; frames with people/vehicles can be missed.\n"
              "      pip install ultralytics   (or pass --no-detect to hide this note)\n")
        return None
    return YOLO(a.model)


def sample_video(vid, path, a, crop, model):
    """Pass 1: look at one frame every `a.every` seconds (using the video's own timestamps,
    so .mov/.webm and variable-frame-rate phone videos work) and record what's in it."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not 1 <= fps <= 240:
        fps = 30.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    samples, idx, next_t, size = [], 0, 0.0, None
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t <= 0 and idx > 0:          # backend gave no timestamp
            t = idx / fps
        if t >= next_t - 1e-3:
            ok, frame = cap.retrieve()
            if ok:
                frame = crop_frame(frame, crop)
                size = frame.shape[1], frame.shape[0]
                g = small_gray(frame)
                boxes = []
                if model is not None:
                    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, classes=list(COCO_TO_OURS),
                                      agnostic_nms=True, verbose=False)[0]
                    boxes = [(COCO_TO_OURS[int(c)], *b)
                             for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxyn.tolist())]
                samples.append(dict(frame=idx, t=t, sharp=sharpness(g), hash=dhash(g), thumb=thumb(g),
                                    boxes=boxes, counts=Counter(b[0] for b in boxes)))
                next_t = (math.floor(t / a.every) + 1) * a.every
                if len(samples) % 20 == 0:
                    print(f"\r  {vid.name}: {t:.0f}s / {dur:.0f}s", end="", flush=True)
        idx += 1
    cap.release()
    print("\r" + " " * 60 + "\r", end="")
    return samples, size


def select_frames(samples, a, weights, detect):
    """Mark every sample with why it was skipped; return the distinct frames, best first."""
    # Sharpness is compared with the frames around it, not the whole video: the stormy
    # part of a clip is often softer than the calm part, and that's the part we want.
    times = [s["t"] for s in samples]
    for s in samples:
        lo = bisect.bisect_left(times, s["t"] - a.sharp_window)
        hi = bisect.bisect_right(times, s["t"] + a.sharp_window)
        s["rel"] = s["sharp"] / max(1e-6, statistics.median(x["sharp"] for x in samples[lo:hi]))
        s["value"] = sum(box_value(b, weights) for b in s["boxes"])
        s["score"] = (min(s["value"], 15) + 0.01) * min(1.0, s["rel"]) ** 0.5 if detect \
            else min(1.5, s["rel"])

    pool = []
    for s in samples:
        if s["rel"] < a.min_sharp_ratio:
            s["why"] = "blurry"
        elif detect and len(s["boxes"]) < a.min_objects:
            s["why"] = "nothing to label found"
        else:
            pool.append(s)

    # Best frames first. A frame is skipped if an already-picked frame from the same scene
    # (similar picture, or within --same-shot seconds) already has most of its objects:
    # what's new (objects not at about the same place, after undoing camera movement) is
    # under --new-share of its value, or under one mid-sized object. Without a detector:
    # similar picture and no part of it changed much.
    picked = []
    for s in sorted(pool, key=lambda x: -x["score"]):
        for p in picked:
            close = hamming(s["hash"], p["hash"]) <= a.dup_dist
            if detect and s["boxes"]:
                if not close and abs(s["t"] - p["t"]) > a.same_shot:
                    continue
                new = new_value(s["boxes"], p["boxes"], weights, camera_shift(s["thumb"], p["thumb"]))
                same = new < max(a.new_share * s["value"], 0.75)
            else:
                same = close and local_change(s["thumb"], p["thumb"]) < a.min_change
            if same:
                s["why"] = f"same as {p['t']:.1f}s"
                break
        else:
            picked.append(s)
    return picked


def split_quota(avail, total):
    """Split `total` evenly over videos; a video with fewer frames gives its leftover to the rest."""
    quota, left = [0] * len(avail), total
    open_ = [i for i, n in enumerate(avail) if n]
    while left > 0 and open_:
        each = max(1, left // len(open_))
        for i in list(open_):
            take = min(each, avail[i] - quota[i], left)
            quota[i] += take
            left -= take
            if quota[i] == avail[i]:
                open_.remove(i)
            if not left:
                break
    return quota


def trim(picked, m, detect):
    """Keep m of the picked frames: the best ones, or (no detector) an even spread over time."""
    if len(picked) <= m:
        return picked
    if detect:
        return picked[:m]
    by_t = sorted(picked, key=lambda x: x["t"])
    return [by_t[round(i * (len(by_t) - 1) / max(1, m - 1))] for i in range(m)]


def rewrite_csv(path, rows, fields, replaced):
    """Write rows to path, keeping the old rows for which replaced(row) is false."""
    old = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if not replaced(r)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + rows)


def cmd_extract(a):
    crops = parse_crops(a.crop)
    unknown = {n for n in crops if n} - {Path(v).name.lower() for v in a.videos}
    if unknown:
        sys.exit(f"--crop names a video that isn't in this run: {', '.join(sorted(unknown))}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_detector(a)
    detect = model is not None

    with tempfile.TemporaryDirectory() as tmp:
        # pass 1: look at every video first, so rare classes can be ranked across all of them
        videos = []
        for i, vid in enumerate(map(Path, a.videos)):
            if not vid.is_file():
                print(f"[skip] {vid} not found (check the name and extension)")
                continue
            sub = Path(tmp) / str(i)
            sub.mkdir()
            path = open_video(vid, sub)
            if path is None:
                continue
            crop = crops.get(vid.name.lower(), crops.get(None))
            samples, size = sample_video(vid, path, a, crop, model)
            if not samples:
                print(f"[skip] no frames read from {vid.name}")
                continue
            tag = re.sub(r"[^A-Za-z0-9-]+", "_", vid.stem).strip("_")[:30] or "video"
            tag += "-" + hashlib.md5(str(vid.resolve()).encode()).hexdigest()[:6]
            videos.append(dict(vid=vid, path=path, samples=samples, size=size, tag=tag, crop=crop))
        if not videos:
            sys.exit("no videos could be read")

        # A frame's worth = its objects, with rare classes counting more (each class must
        # end up with 10%+ of the boxes, and tornado footage is mostly cars).
        seen = Counter()
        for v in videos:
            for s in v["samples"]:
                seen.update(s["counts"])
        weights = {}
        if detect:
            avg = sum(seen.values()) / 6
            weights = {k: min(4.0, max(1.0, math.sqrt(avg / seen[k]))) if seen[k] else 1.0 for k in range(6)}
            print("Objects seen in sampled frames: " + obj_summary(seen))

        # --total is shared out over the videos, so no single video crowds out the others
        distinct = [select_frames(v["samples"], a, weights, detect) for v in videos]
        quota = split_quota([len(d) for d in distinct], a.total)
        for v, d, m in zip(videos, distinct, quota):
            keep = trim(d, m, detect)
            keep_ids = {id(s) for s in keep}
            for s in d:
                s["why"] = "saved" if id(s) in keep_ids else f"over --total {a.total}"
            v["picked"] = sorted(keep, key=lambda x: x["t"])

        log_rows, sample_rows, total, left_out = [], [], Counter(), 0
        for v in videos:
            vid, samples, size, picked = v["vid"], v["samples"], v["size"], v["picked"]

            # pass 2: save the picked frames at full resolution
            want = {s["frame"]: s for s in picked}
            cap = cv2.VideoCapture(v["path"])
            idx, saved, got = 0, 0, Counter()
            while want and cap.grab():
                if idx in want:
                    ok, frame = cap.retrieve()
                    s = want.pop(idx)
                    if ok:
                        fname = f"{v['tag']}__f{idx:07d}.jpg"
                        imwrite_jpg(out / fname, crop_frame(frame, v["crop"]))
                        log_rows.append(dict(candidate=fname, video=vid.name, frame=idx,
                                             time_s=f"{s['t']:.2f}", objects=obj_summary(s["counts"])))
                        got.update(s["counts"])
                        saved += 1
                    else:
                        s["why"] = "could not decode"
                idx += 1
            cap.release()
            total.update(got)
            for s in samples:
                sample_rows.append(dict(video=vid.name, frame=s["frame"], time_s=f"{s['t']:.2f}",
                                        sharpness=f"{s['rel']:.2f}", objects=obj_summary(s["counts"]),
                                        decision=s["why"]))

            why = Counter("similar to a saved frame" if s["why"].startswith("same as") else
                          "over --total" if s["why"].startswith("over") else s["why"] for s in samples)
            left_out += why["over --total"]
            parts = [f"{why[k]} {k}" for k in ("blurry", "nothing to label found",
                                                "similar to a saved frame", "over --total") if why[k]]
            print(f"{vid.name}: {size[0]}x{size[1]}{' (cropped)' if v['crop'] else ''}, "
                  f"{samples[-1]['t']:.0f}s, looked at {len(samples)} frames"
                  f" -> skipped {', '.join(parts) or 'none'} -> saved {saved}")
            if detect:
                print(f"  objects in saved frames: {obj_summary(got)}")
            if max(size) < MIN_LONG_SIDE:
                print(f"  WARNING: frames are {size[0]}x{size[1]}; the rubric asks for 1280+. "
                      f"Look for a higher-resolution copy of this video.")

    new_names = {r["candidate"] for r in log_rows}
    rewrite_csv(out / "_extract_log.csv", log_rows, ["candidate", "video", "frame", "time_s", "objects"],
                lambda r: r["candidate"] in new_names)
    done = {v["vid"].name for v in videos}
    rewrite_csv(out / "_extract_samples.csv", sample_rows,
                ["video", "frame", "time_s", "sharpness", "objects", "decision"],
                lambda r: r["video"] in done)

    n = len(log_rows)
    print(f"\nSaved {n} candidates (--total {a.total}).", end=" ")
    if left_out:
        print(f"{left_out} more distinct frames were left out; raise --total to get them.")
    elif n < a.total:
        print(f"That's every distinct frame{' with people/vehicles' if detect else ''} in these videos.")
    else:
        print()
    if n < MIN_IMAGES * 1.3:
        print(f"  You need {MIN_IMAGES} after deleting bad ones, so {n} leaves little room. "
              + ("Raise --total, " if left_out else "") + "add more videos"
              + (", or use --min-objects 0" if detect and not left_out else "") + ".")
    if detect:
        print(f"Objects in saved frames: {obj_summary(total)}")
        rare = [CLASSES[k] for k in range(6) if total[k] < 0.1 * sum(total.values())]
        if rare:
            print(f"  Under 10% of boxes: {', '.join(rare)}. Those need more footage; "
                  f"these videos barely show them.")
    print(f"\nCandidates are in {out}/ ({out / '_extract_samples.csv'} lists every frame looked at "
          f"and why it was skipped).\nDelete any with watermarks, overlay text, logos, ads, titles, "
          f"or that look too similar, then run:  number {out} --name <name>")


# ----------------------------------------------------------------- number
def cmd_number(a):
    src = Path(a.candidates)
    check_name(a.name)
    dest = Path(a.out or a.name)
    img_dir = dest / "images"
    if img_dir.exists() and any(img_dir.iterdir()) and not a.force:
        sys.exit(f"{img_dir} already has files. Use --force to overwrite.")
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)

    log = {}
    if (src / "_extract_log.csv").exists():
        with open(src / "_extract_log.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                log[r["candidate"]] = r
    files = list_images(src)
    if not files:
        sys.exit(f"no images in {src}")
    files.sort(key=lambda p: (log.get(p.name, {}).get("video", p.name),
                              int(log.get(p.name, {}).get("frame", 0) or 0), p.name))

    rows, videos, small = [], set(), 0
    for i, p in enumerate(files, 1):
        new = img_dir / f"{a.name}_{i:04d}.jpg"
        img = imread(p)
        if img is None:
            print(f"  [skip] unreadable: {p.name}")
            continue
        if p.suffix.lower() in (".jpg", ".jpeg"):
            shutil.copyfile(p, new)
        else:
            imwrite_jpg(new, img)
        if max(img.shape[:2]) < MIN_LONG_SIDE:
            small += 1
        r = log.get(p.name, {})
        videos.add(r.get("video", "(not from extract)"))
        rows.append([new.name, r.get("video", p.name), r.get("frame", ""), r.get("time_s", "")])

    with open(dest / "sources.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "source", "frame", "time_s"])
        w.writerows(rows)
    print(f"{len(rows)} images -> {img_dir}/  (source list: {dest / 'sources.csv'})")
    if len(rows) < MIN_IMAGES:
        print(f"WARNING: you need {MIN_IMAGES} images; you have {len(rows)}.")
    if len(rows) > MIN_IMAGES:
        print(f"Note: {len(rows)} images (more than {MIN_IMAGES}); every one must be fully labeled.")
    if log and len(videos) < 3:
        print(f"WARNING: images come from {len(videos)} video(s); the rubric needs 3+.")
    if small:
        print(f"WARNING: {small} image(s) have a long side under {MIN_LONG_SIDE}px.")


# ----------------------------------------------------------------- prelabel
def cmd_prelabel(a):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("prelabel needs:  pip install ultralytics")
    root = Path(a.dataset)
    img_dir, lbl_dir = root / "images", root / "labels"
    if not img_dir.is_dir() or not list_images(img_dir):
        sys.exit(f"No images in {img_dir}/. Number your candidates into it first:\n"
                 f"  python {Path(sys.argv[0]).name} number candidates --name {root.name}")
    lbl_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(a.model)
    counts, done, skipped = Counter(), 0, 0
    for img in list_images(img_dir):
        out = lbl_dir / f"{img.stem}.txt"
        if out.exists() and not a.force:
            skipped += 1
            continue
        # agnostic NMS: one box per object (a pickup otherwise comes out as both car AND truck)
        r = model.predict(str(img), imgsz=a.imgsz, conf=a.conf, classes=list(COCO_TO_OURS),
                          agnostic_nms=True, verbose=False)[0]
        lines = []
        for c, (x, y, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
            k = COCO_TO_OURS[int(c)]
            counts[k] += 1
            lines.append(f"{k} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        done += 1
    write_meta(root)
    print(f"Draft labels written for {done} images ({skipped} already had labels; --force to redo).")
    print("Drafts by class: " + ", ".join(f"{CLASSES[k]} {counts[k]}" for k in range(6)))
    print("These are DRAFTS. The model misses objects in bad weather and makes wrong boxes:\n"
          "open every image in your labeling tool and fix, add, delete, and tighten boxes.")


# ----------------------------------------------------------------- crop
def parse_numbers(spec):
    """'1-7,65-103,110' -> [1..7, 65..103, 110]"""
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        if not a.isdigit() or (b and not b.isdigit()):
            sys.exit(f"can't read image numbers '{spec}' (use e.g. 1-7,65-103)")
        out += range(int(a), int(b or a) + 1)
    return out


def crop_label_file(path, W, H, box, min_px=4):
    """Move YOLO boxes into the cropped picture; boxes cut by the new edge are clipped to it.
    Returns (kept, dropped)."""
    x, y, w, h = box
    boxes = parse_yolo(path)
    if boxes is None:
        return None
    lines, dropped = [], 0
    for c, cx, cy, bw, bh in boxes:
        x0, x1 = max(0.0, (cx - bw / 2) * W - x), min(float(w), (cx + bw / 2) * W - x)
        y0, y1 = max(0.0, (cy - bh / 2) * H - y), min(float(h), (cy + bh / 2) * H - y)
        if x1 - x0 < min_px or y1 - y0 < min_px:
            dropped += 1
            continue
        lines.append(f"{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines), dropped


def cmd_crop(a):
    root = Path(a.dataset)
    name = root.name
    try:
        box = [int(v) for v in a.box.split(",")]
    except ValueError:
        box = []
    if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
        sys.exit("--box must be x,y,w,h in pixels: the part of the picture to KEEP")
    x, y, w, h = box
    if max(w, h) < MIN_LONG_SIDE:
        print(f"WARNING: the cropped images will be {w}x{h}; the rubric asks for {MIN_LONG_SIDE}+.")

    sources = {}
    if (root / "sources.csv").exists():
        with open(root / "sources.csv", encoding="utf-8") as f:
            sources = {r["image"]: r for r in csv.DictReader(f)}
    cand_dir = Path(a.candidates)

    def crop_file(p):
        """Crop one image in place. 'done' if it was cropped, 'already' if it already has the
        cropped size, or an error message."""
        img = imread(p)
        if img is None:
            return "unreadable"
        H, W = img.shape[:2]
        if (W, H) == (w, h):
            return "already"
        if x + w > W or y + h > H:
            return f"--box doesn't fit inside {W}x{H}"
        imwrite_jpg(p, img[y:y + h, x:x + w])
        return "done", W, H

    done, kept, dropped, cands = 0, 0, 0, 0
    for n in parse_numbers(a.images):
        p = root / "images" / f"{name}_{n:04d}.jpg"
        if not p.exists():
            print(f"  [skip] {p.name} not found")
            continue
        r = crop_file(p)
        if r == "already":
            print(f"  [skip] {p.name} is already {w}x{h}")
            continue
        if isinstance(r, str):
            print(f"  [skip] {p.name}: {r}")
            continue
        _, W, H = r
        done += 1
        lp = root / "labels" / f"{p.stem}.txt"
        if lp.exists():
            res = crop_label_file(lp, W, H, box)
            if res is None:
                print(f"  WARNING: {lp.name} isn't YOLO format; fix its boxes by hand")
            else:
                kept += res[0]
                dropped += res[1]
        # the candidate this image came from, so re-running `number` keeps the crop
        s = sources.get(p.name)
        if s and s.get("frame") and cand_dir.is_dir():
            stem = re.sub(r"[^A-Za-z0-9-]+", "_", Path(s["source"]).stem).strip("_")[:30] or "video"
            for c in cand_dir.glob(f"{stem}-*__f{int(s['frame']):07d}.jpg"):
                if isinstance(crop_file(c), tuple):
                    cands += 1
    print(f"Cropped {done} images to {w}x{h}" + (f" and their labels ({kept} boxes kept, {dropped} "
          f"fell outside the crop)" if kept or dropped else "") +
          (f", plus {cands} matching frames in {cand_dir}/" if cands else "") + ".")
    if done:
        print(f"Look at a few to check nothing is left:  {root / 'images'}")


# ----------------------------------------------------------------- pack
def canon_stem(stem):
    stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)                  # Roboflow hash
    stem = re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.I)  # Roboflow _jpg
    stem = re.sub(r"^[0-9a-f]{8}-", "", stem)                         # Label Studio prefix
    return stem


def names_from_yaml(p):
    txt = Path(p).read_text(encoding="utf-8-sig", errors="ignore")
    m = re.search(r"^names:\s*\[(.*?)\]", txt, re.M | re.S)
    if m:
        return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    m = re.search(r"^names:[ \t]*\n((?:(?:[ \t]+|-).*\n?)+)", txt, re.M)
    if m:
        names = {}
        for line in m.group(1).splitlines():
            kv = re.match(r"\s*(\d+)\s*:\s*(.+?)\s*$", line)
            li = re.match(r"\s*-\s*(.+?)\s*$", line)
            if kv:
                names[int(kv.group(1))] = kv.group(2).strip("'\"")
            elif li:
                names[len(names)] = li.group(1).strip("'\"")
        if names:
            return [names.get(i, f"?{i}") for i in range(max(names) + 1)]
    return None


def find_class_names(root):
    """Look for the tool's class list (shallowest file wins)."""
    cands = sorted(root.rglob("*"), key=lambda p: len(p.parts))
    for p in cands:
        if p.suffix.lower() in (".yaml", ".yml"):
            names = names_from_yaml(p)
            if names:
                return names, p
    for p in cands:
        if p.name.lower() in ("classes.txt", "obj.names", "_darknet.labels"):
            names = [l.strip() for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
            if names:
                return names, p
    return None, None


def parse_yolo(path):
    """Return list of (cls, x, y, w, h) or None if the file isn't YOLO."""
    out = []
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        t = line.split()
        if not t:
            continue
        if len(t) != 5:
            return None
        try:
            out.append((int(float(t[0])), *map(float, t[1:])))
        except ValueError:
            return None
    return out


def cmd_pack(a):
    check_name(a.name)
    src = Path(a.export)
    tmp = None
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp())
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        src = tmp
    try:
        _pack(a, src)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def _pack(a, src):
    dest = Path(a.out or a.name)
    orig_dir = Path(a.images) if a.images else dest / "images"

    if a.classes:
        names, where = [s.strip() for s in a.classes.split(",")], "--classes"
    else:
        names, where = find_class_names(src)
    if names is None:
        names, where = CLASSES, None
        print("WARNING: no class list found in the export; assuming the tool used the assignment "
              "order (person,car,truck,motorcycle,bus,bike).\n         If your tool used another "
              "order, rerun with --classes name0,name1,...")
    remap = {i: ALIASES.get(norm_name(n)) for i, n in enumerate(names)}
    if isinstance(where, Path):
        where = where.relative_to(src)
    print(f"Tool class order ({where or 'assumed'}): " +
          ", ".join(f"{i}={n}" for i, n in enumerate(names)))
    print("Remapped to:  " + ", ".join(
        f"{n}->{remap[i]}" if remap[i] is not None else f"{n}->(not a target class)"
        for i, n in enumerate(names)))
    if any(remap[i] is not None and remap[i] != i for i in remap):
        print("  (the tool's IDs differ from the assignment IDs - fixing them now)")

    # labels in the export
    skip_names = {"classes.txt", "obj.names", "notes.txt"}
    labels = {}
    for p in src.rglob("*.txt"):
        if p.name.lower() in skip_names or p.name.lower().startswith("readme"):
            continue
        boxes = parse_yolo(p)
        if boxes is None:
            continue
        stem = canon_stem(p.stem)
        if stem in labels:
            print(f"WARNING: two label files map to {stem}; keeping {p}")
        labels[stem] = boxes

    # images: prefer your original full-resolution files
    exp_imgs = {canon_stem(p.stem): p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS}
    orig_imgs = {p.stem: p for p in list_images(orig_dir)} if orig_dir.exists() else {}
    stems = sorted(orig_imgs or exp_imgs)
    if not stems:
        sys.exit("No images found. Pass --images <folder with your numbered images>.")

    # A plain stretch-resize in the tool keeps normalized boxes valid; letterbox/crop does not.
    shifted = []
    for stem in stems:
        if stem in orig_imgs and stem in exp_imgs:
            o, e = imread(orig_imgs[stem]), imread(exp_imgs[stem])
            if o is not None and e is not None:
                go = cv2.resize(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
                ge = cv2.resize(cv2.cvtColor(e, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
                if float(np.mean(cv2.absdiff(go, ge))) > 12:
                    shifted.append(stem)
    if shifted:
        sys.exit(f"ERROR: the export's images don't line up with your originals ({len(shifted)} images, "
                 f"e.g. {shifted[0]}).\nThe tool letterboxed or cropped them, so the boxes would be "
                 f"in the wrong place. Re-export with NO resize/crop preprocessing. Nothing was changed.")

    out_lbl = dest / "labels"
    out_img = dest / "images"
    if out_lbl.exists():
        prev = dest / "labels_prev"
        shutil.rmtree(prev, ignore_errors=True)
        out_lbl.rename(prev)
        print(f"(old labels moved to {prev}/)")
    out_lbl.mkdir(parents=True)
    out_img.mkdir(parents=True, exist_ok=True)

    missing, bad_class = [], Counter()
    for stem in stems:
        src_img = orig_imgs.get(stem) or exp_imgs[stem]
        if src_img.parent.resolve() != out_img.resolve():
            target = out_img / f"{stem}.jpg"
            if src_img.suffix.lower() in (".jpg", ".jpeg"):
                shutil.copyfile(src_img, target)
            else:
                imwrite_jpg(target, imread(src_img))
        lines = []
        for c, x, y, w, h in labels.get(stem, []):
            k = remap.get(c)
            if k is None:
                bad_class[names[c] if 0 <= c < len(names) else str(c)] += 1
                continue
            x0, y0 = max(0.0, x - w / 2), max(0.0, y - h / 2)
            x1, y1 = min(1.0, x + w / 2), min(1.0, y + h / 2)
            if x1 <= x0 or y1 <= y0:
                continue
            lines.append(f"{k} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}")
        if stem not in labels:
            missing.append(stem)
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                             encoding="utf-8")
    write_meta(dest)

    extra = sorted(set(labels) - set(stems))
    if extra:
        print(f"WARNING: {len(extra)} label file(s) match no image, e.g. {extra[:3]}")
    if missing:
        print(f"WARNING: {len(missing)} image(s) had no label in the export (wrote empty files), "
              f"e.g. {missing[:3]}.\n         Some tools leave out images that have no boxes or "
              f"aren't marked done.")
    if bad_class:
        print(f"WARNING: dropped boxes with non-target classes: {dict(bad_class)}")

    print()
    ok = run_check(dest, preview=a.preview)
    if not a.no_zip:
        z = make_zip(dest)
        print(f"\nZip: {z}" + ("" if ok else "   (fix the errors above before submitting)"))
    if not ok:
        sys.exit(1)


def make_zip(root):
    root = Path(root)
    zpath = root.parent / f"{root.name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("images", "labels"):
            for p in sorted((root / sub).iterdir()):
                if p.is_file():
                    z.write(p, f"{root.name}/{sub}/{p.name}")
        z.write(root / "data.yaml", f"{root.name}/data.yaml")
    return zpath


# ----------------------------------------------------------------- check
def iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0


def run_check(root, preview=False):
    root = Path(root)
    errs, warns = [], []
    img_dir, lbl_dir = root / "images", root / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        print(f"ERROR: {root} needs images/ and labels/ folders")
        return False

    imgs = sorted(p for p in img_dir.iterdir() if p.is_file())
    non_jpg = [p.name for p in imgs if p.suffix.lower() != ".jpg"]
    if non_jpg:
        errs.append(f"{len(non_jpg)} image(s) are not .jpg, e.g. {non_jpg[:3]}")
    imgs = [p for p in imgs if p.suffix.lower() in IMG_EXTS]

    # names + numbering
    prefixes, seqs, badname = set(), [], []
    for p in imgs:
        m = re.match(r"^(.+)_(\d{4})$", p.stem)
        if not m or not NAME_RE.match(m.group(1)):
            badname.append(p.name)
        else:
            prefixes.add(m.group(1))
            seqs.append(int(m.group(2)))
    if badname:
        errs.append(f"{len(badname)} file name(s) don't follow WeatherType_G#_StudentID_0001.jpg, "
                    f"e.g. {badname[:3]}")
    if len(prefixes) > 1:
        errs.append(f"mixed name prefixes: {sorted(prefixes)}")
    if seqs and sorted(seqs) != list(range(1, len(seqs) + 1)):
        warns.append("sequence numbers are not a clean 0001..N run")

    # classes.txt / data.yaml
    ct = lbl_dir / "classes.txt"
    if ct.exists():
        got = [l.strip() for l in ct.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
        if got != CLASSES:
            errs.append(f"labels/classes.txt is {got}, should be {CLASSES}")
    else:
        warns.append("labels/classes.txt missing")
    if not (root / "data.yaml").exists():
        warns.append("data.yaml missing")
    else:
        names = names_from_yaml(root / "data.yaml")
        if names and names != CLASSES:
            errs.append(f"data.yaml names are {names}, should be {CLASSES}")

    # per image
    counts = Counter()
    small, empty, hashes = [], [], {}
    total = 0
    for p in imgs:
        img = imread(p)
        if img is None:
            errs.append(f"unreadable image {p.name}")
            continue
        H, W = img.shape[:2]
        if max(W, H) < MIN_LONG_SIDE:
            small.append(f"{p.name} ({W}x{H})")
        hashes[p.name] = dhash(small_gray(img))
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.exists():
            errs.append(f"no label file for {p.name}")
            continue
        boxes = []
        for n, line in enumerate(lp.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
            t = line.split()
            if not t:
                continue
            where = f"{lp.name} line {n}"
            if len(t) != 5:
                errs.append(f"{where}: needs 5 values, has {len(t)}")
                continue
            try:
                c = int(t[0])
                x, y, w, h = map(float, t[1:])
            except ValueError:
                errs.append(f"{where}: not numbers / class not an integer: '{line.strip()}'")
                continue
            if not 0 <= c <= 5:
                errs.append(f"{where}: class {c} is outside 0-5")
                continue
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                errs.append(f"{where}: coordinates must be normalized 0-1 (got {x} {y} {w} {h})")
                continue
            if x - w / 2 < -1e-3 or x + w / 2 > 1 + 1e-3 or y - h / 2 < -1e-3 or y + h / 2 > 1 + 1e-3:
                warns.append(f"{where}: box goes past the image edge")
            if w * W < 5 or h * H < 5:
                warns.append(f"{where}: tiny box ({w * W:.0f}x{h * H:.0f}px) - real object or a stray click?")
            for b in boxes:
                if iou(b[1:], (x, y, w, h)) > 0.9:
                    msg = "duplicate box" if b[0] == c else f"same box labeled {CLASSES[b[0]]} AND {CLASSES[c]}"
                    warns.append(f"{where}: {msg}")
            boxes.append((c, x, y, w, h))
        if not boxes:
            empty.append(p.name)
        for b in boxes:
            counts[b[0]] += 1
        total += len(boxes)
        if preview:
            draw_preview(root, p, img, boxes)

    orphans = sorted({p.stem for p in lbl_dir.glob("*.txt")} - {p.stem for p in imgs} - {"classes"})
    if orphans:
        warns.append(f"{len(orphans)} label file(s) without an image, e.g. {orphans[:3]}")
    if empty:
        warns.append(f"{len(empty)} image(s) have no boxes: {empty[:5]}")
    if small:
        warns.append(f"{len(small)} image(s) under {MIN_LONG_SIDE}px on the long side: {small[:3]}")

    # near-duplicates
    names = list(hashes)
    seen, clusters = set(), []
    for i, a_ in enumerate(names):
        if a_ in seen:
            continue
        group = [a_] + [b for b in names[i + 1:] if b not in seen and hamming(hashes[a_], hashes[b]) <= 6]
        seen.update(group)
        if len(group) > 1:
            clusters.append(group)
    if clusters:
        n_dupe = sum(len(g) - 1 for g in clusters)
        biggest = max(clusters, key=len)
        warns.append(f"{n_dupe} image(s) are near-copies of another image (biggest group: {len(biggest)} "
                     f"images, {biggest[0]} ... {biggest[-1]}). The rubric grades scene diversity.")

    # report
    print(f"== {root.name} ==")
    print(f"images: {len(imgs)} (need {MIN_IMAGES})   boxes: {total} (need {MIN_BOXES})")
    for k in range(6):
        share = counts[k] / total if total else 0
        need = max(0, math.ceil((MIN_CLASS_SHARE * total - counts[k]) / (1 - MIN_CLASS_SHARE)))
        flag = "ok" if share >= MIN_CLASS_SHARE else f"LOW - about {need} more {CLASSES[k]} boxes needed"
        print(f"  {k} {CLASSES[k]:<11}{counts[k]:>5}  {share * 100:5.1f}%  {flag}")
    if len(imgs) < MIN_IMAGES:
        errs.append(f"only {len(imgs)} images")
    if total < MIN_BOXES:
        errs.append(f"only {total} boxes")
    low = [CLASSES[k] for k in range(6) if total and counts[k] / total < MIN_CLASS_SHARE]
    if low:
        errs.append(f"classes under 10%: {', '.join(low)}")
    for title, items in (("ERRORS", errs), ("WARNINGS", warns)):
        if items:
            print(f"\n{title} ({len(items)}):")
            for s in items[:40]:
                print("  - " + s)
            if len(items) > 40:
                print(f"  ... and {len(items) - 40} more")
    if preview:
        print(f"\nPreviews with boxes drawn: {root.parent / (root.name + '_preview')}/")
    print("\nPASS" if not errs else "\nNOT READY")
    return not errs


COLORS = [(60, 60, 255), (255, 120, 0), (0, 165, 255), (0, 220, 0), (0, 230, 230), (255, 0, 255)]


def draw_preview(root, p, img, boxes):
    out = root.parent / f"{root.name}_preview"
    out.mkdir(exist_ok=True)
    H, W = img.shape[:2]
    im = img.copy()
    t = max(2, round(max(W, H) / 700))
    for c, x, y, w, h in boxes:
        x0, y0, x1, y1 = (round((x - w / 2) * W), round((y - h / 2) * H),
                          round((x + w / 2) * W), round((y + h / 2) * H))
        cv2.rectangle(im, (x0, y0), (x1, y1), COLORS[c], t)
        cv2.putText(im, CLASSES[c], (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * t, COLORS[c], max(1, t - 1), cv2.LINE_AA)
    imwrite_jpg(out / p.name, im, 85)


def cmd_check(a):
    path = Path(a.dataset)
    if path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as d:
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                if bad:
                    sys.exit(f"ERROR: zip is corrupted at {bad}")
                z.extractall(d)
            tops = [p for p in Path(d).iterdir() if p.is_dir() and not p.name.startswith("__MACOSX")]
            root = tops[0] if len(tops) == 1 and not (Path(d) / "images").exists() else Path(d)
            if a.preview:
                print("(--preview is ignored for zips; check the unzipped folder instead)")
            ok = run_check(root)
    else:
        ok = run_check(path, preview=a.preview)
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("extract", help="videos -> candidate frames")
    s.add_argument("videos", nargs="+")
    s.add_argument("--out", default="candidates")
    s.add_argument("--every", type=float, default=0.5, help="seconds between sampled frames (default 0.5)")
    s.add_argument("--total", type=int, default=180,
                   help="how many candidates to save, shared evenly over the videos, keeping the frames "
                        "with the most/rarest objects (default 180; you need 100 after deleting bad ones)")
    s.add_argument("--new-share", type=float, default=0.3,
                   help="a frame of the same scene as a saved one counts as new if at least this share "
                        "of its objects is new (default 0.3)")
    s.add_argument("--same-shot", type=float, default=30,
                   help="frames this many seconds apart in one video are compared for repeats even if "
                        "the picture changed, e.g. dust or debris (default 30)")
    s.add_argument("--min-objects", type=int, default=1,
                   help="skip frames where the detector finds fewer people/vehicles (default 1, 0 = keep all)")
    s.add_argument("--model", default="yolo11m.pt", help="ultralytics weights for finding objects (default yolo11m.pt)")
    s.add_argument("--conf", type=float, default=0.25, help="detector confidence (default 0.25)")
    s.add_argument("--imgsz", type=int, default=1280, help="detector input size (default 1280)")
    s.add_argument("--no-detect", action="store_true",
                   help="don't use a detector; pick frames by how much the picture changes")
    s.add_argument("--dup-dist", type=int, default=10,
                   help="frames whose 64-bit dHash differs by more than this are a different scene (default 10)")
    s.add_argument("--min-change", type=float, default=20,
                   help="--no-detect only: a same-scene frame is new if some part of it changed this much (0-255, default 20)")
    s.add_argument("--min-sharp-ratio", type=float, default=0.3,
                   help="skip frames less sharp than this x the frames around them (default 0.3)")
    s.add_argument("--sharp-window", type=float, default=10,
                   help="seconds either side used for that sharpness comparison (default 10)")
    s.add_argument("--crop", action="append",
                   help="x,y,w,h crop in pixels for every video, or VIDEO=x,y,w,h for one video, e.g. "
                        "video6.mp4=0,0,1920,1000 to cut off a credit line at the bottom (repeatable)")
    s.set_defaults(func=cmd_extract)

    s = sub.add_parser("number", help="candidates -> <name>/images/<name>_0001.jpg ...")
    s.add_argument("candidates")
    s.add_argument("--name", required=True, help="e.g. tornado_G10_115368074")
    s.add_argument("--out", help="dataset folder (default: same as --name)")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_number)

    s = sub.add_parser("prelabel", help="optional draft boxes from a pretrained COCO model")
    s.add_argument("dataset", help="folder containing images/")
    s.add_argument("--model", default="yolo11l.pt", help="ultralytics weights (default yolo11l.pt)")
    s.add_argument("--conf", type=float, default=0.3)
    s.add_argument("--imgsz", type=int, default=1280)
    s.add_argument("--force", action="store_true", help="overwrite existing label files")
    s.set_defaults(func=cmd_prelabel)

    s = sub.add_parser("crop", help="crop numbered images (and their labels) to cut off overlay text")
    s.add_argument("dataset", help="folder containing images/ and labels/")
    s.add_argument("images", help="image numbers, e.g. 1-7,65-103")
    s.add_argument("--box", required=True, help="x,y,w,h in pixels of the part to KEEP, e.g. 0,90,1280,596")
    s.add_argument("--candidates", default="candidates",
                   help="also crop the matching frames here, so re-running number keeps the crop "
                        "(default candidates)")
    s.set_defaults(func=cmd_crop)

    s = sub.add_parser("pack", help="labeling-tool export -> final folder + zip")
    s.add_argument("export", help="the tool's export (.zip or folder)")
    s.add_argument("--name", required=True, help="e.g. tornado_G10_115368074")
    s.add_argument("--out", help="dataset folder (default: same as --name)")
    s.add_argument("--images", help="folder with your numbered originals (default: <name>/images)")
    s.add_argument("--classes", help="the tool's class order if the export has no class list, "
                                     "e.g. person,car,truck,motorcycle,bus,bike")
    s.add_argument("--preview", action="store_true", help="also draw boxes into <name>_preview/")
    s.add_argument("--no-zip", action="store_true")
    s.set_defaults(func=cmd_pack)

    s = sub.add_parser("check", help="validate a dataset folder or zip")
    s.add_argument("dataset")
    s.add_argument("--preview", action="store_true", help="draw boxes into <name>_preview/")
    s.set_defaults(func=cmd_check)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
