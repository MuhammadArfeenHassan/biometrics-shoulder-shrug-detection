"""
Shoulder Shrug Detection Pipeline
==================================
Biometrics 5 - Assignment

Pipeline:
  1. Face detection per frame using:
       - Primary: pre-trained CNN (OpenCV DNN: ResNet-10 SSD).
       - Fallback: Viola-Jones (Haar cascade) if DNN fails or model unavailable.
  2. Shoulder line fitting:
       - For each side, define an ROI below the chin.
       - Build a binary mask of the (dark) shirt via Otsu thresholding,
         keep only the largest connected component.
       - For each column, take the topmost shirt pixel - this traces the
         actual shoulder seam.
       - Fit a robust line via RANSAC, refine with least squares on inliers.
       - Compute combined midpoint of the two shoulder-tip endpoints.
  3. Shrug detection:
       - Track the vertical gap between the head bottom and the shoulder
         midpoint, normalized by face height (scale-invariant).
       - Maintain a rolling baseline (median of recent neutral frames).
       - Smooth the signal with a moving average to suppress jitter.
       - Detect events when the smoothed signal drops below baseline by a
         dynamic threshold for >= MIN_EVENT_FRAMES, with a refractory period
         between events.
  4. Visualization:
       - Head: green box.
       - Shoulders: two yellow lines (one per shoulder) + magenta midpoint
         dot. During a detected shrug, lines turn RED and "SHRUG DETECTED"
         text is overlaid.
       - Output: annotated MP4 file + events.txt log.

Usage (Windows):
  python shrug_detection.py

  - Place IMG_0437_3.mp4 (or update VIDEO_PATH below) in the same folder.
  - On first run, the DNN model files will be downloaded automatically
    (~10MB) if internet is available; otherwise Haar cascade is used.

Output:
  - output_annotated.mp4
  - events.txt
"""

import cv2
import numpy as np
import os
import sys
import urllib.request

# ============================================================================
# CONFIGURATION
# ============================================================================
VIDEO_PATH       = r'C:\Users\muham\OneDrive\Desktop\Biometrics 6\IMG_0437_3.MP4'
OUTPUT_VIDEO     = 'output_annotated.mp4'           # Annotated output
EVENTS_FILE      = 'events.txt'                     # Event log

# DNN face detector (downloaded on first run)
DNN_PROTO_URL    = 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt'
DNN_MODEL_URL    = 'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel'
DNN_PROTO_PATH   = 'deploy.prototxt'
DNN_MODEL_PATH   = 'res10_300x300_ssd_iter_140000.caffemodel'
DNN_CONF_THRESH  = 0.5

# Shrug detection parameters
SMOOTH_WINDOW_S    = 0.20    # seconds - moving average over signal
BASELINE_WINDOW_S  = 12#4.0     # seconds - rolling baseline (median)
TRIGGER_DROP_FRAC  = 0.018 #0.025   # fraction of face height - main threshold
                              # (calibrated from this video's signal analysis;
                              # lower = more sensitive, raise to 0.03 if too noisy)
MIN_EVENT_FRAMES   = 4       # minimum frames above threshold to count as event
REFRACTORY_S       = 1.0     # seconds between event onsets

# Visualization
DRAW_DEBUG_ROI = False
LINE_THICK     = 4
HEAD_BOX_COLOR = (0, 255, 0)
LINE_COLOR     = (0, 255, 255)   # yellow normally
SHRUG_COLOR    = (0, 0, 255)     # red during shrug
MID_COLOR      = (255, 0, 255)   # magenta midpoint dot

# Live preview (set to False to skip the OpenCV window during processing)
SHOW_PREVIEW         = True
PREVIEW_MAX_WIDTH    = 720       # downscale preview window to this width


# ============================================================================
# FACE DETECTION
# ============================================================================
HAAR_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
haar = cv2.CascadeClassifier(HAAR_PATH)
dnn_net = None


def ensure_dnn():
    """Download DNN model files if missing. Returns True if model is ready."""
    try:
        if not os.path.exists(DNN_PROTO_PATH):
            print(f"  Downloading {DNN_PROTO_PATH} ...")
            urllib.request.urlretrieve(DNN_PROTO_URL, DNN_PROTO_PATH)
        if not os.path.exists(DNN_MODEL_PATH):
            print(f"  Downloading {DNN_MODEL_PATH} (~10MB) ...")
            urllib.request.urlretrieve(DNN_MODEL_URL, DNN_MODEL_PATH)
        return True
    except Exception as e:
        print(f"  WARNING: could not download DNN model: {e}")
        print(f"  Will use Haar cascade only.")
        return False


def init_dnn():
    """Initialize DNN face detector. Returns the net or None."""
    if not ensure_dnn():
        return None
    try:
        net = cv2.dnn.readNetFromCaffe(DNN_PROTO_PATH, DNN_MODEL_PATH)
        return net
    except Exception as e:
        print(f"  WARNING: failed to load DNN: {e}")
        return None


def detect_face_dnn(frame):
    """CNN-based face detection. Returns ((x,y,w,h), conf) or (None, 0)."""
    if dnn_net is None:
        return None, 0.0
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                  (300, 300), (104.0, 177.0, 123.0))
    dnn_net.setInput(blob)
    detections = dnn_net.forward()
    best, best_conf = None, 0.0
    for i in range(detections.shape[2]):
        c = float(detections[0, 0, i, 2])
        if c > DNN_CONF_THRESH and c > best_conf:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w - 1, x2); y2 = min(h - 1, y2)
            if x2 > x1 and y2 > y1:
                best = (x1, y1, x2 - x1, y2 - y1)
                best_conf = c
    return best, best_conf


def detect_face_haar(gray):
    """Viola-Jones face detection. Returns (x,y,w,h) or None."""
    faces = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                   minSize=(60, 60))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def detect_face(frame, gray):
    """Try CNN first; fall back to Haar."""
    face, conf = detect_face_dnn(frame)
    if face is not None:
        return face, 'CNN', conf
    face = detect_face_haar(gray)
    if face is not None:
        return face, 'Haar', 1.0
    return None, None, 0.0


# ============================================================================
# SHOULDER DETECTION
# ============================================================================
def find_shirt_top_edge(roi_gray):
    """
    For each column in the ROI, return the topmost row where the dark shirt
    begins. Uses Otsu thresholding + largest-connected-component filtering
    to suppress shadows, vents, and other dark artifacts.
    """
    h, w = roi_gray.shape
    if h < 20 or w < 20:
        return np.empty((0, 2), dtype=np.float32)

    _, mask = cv2.threshold(roi_gray, 0, 255,
                             cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.empty((0, 2), dtype=np.float32)
    sizes = stats[1:, cv2.CC_STAT_AREA]
    biggest = 1 + int(np.argmax(sizes))
    shirt_mask = (labels == biggest).astype(np.uint8) * 255

    pts = []
    for x in range(w):
        col = shirt_mask[:, x]
        idx = int(np.argmax(col > 0))
        if col[idx] > 0:
            pts.append((x, idx))
    return np.array(pts, dtype=np.float32)


def ransac_line(points, n_iters=200, dist_thresh=4.0, slope_max=1.0):
    """Robust line fit y = m*x + b. Returns (m, b) or None."""
    if len(points) < 10:
        return None
    rng = np.random.default_rng(42)
    n = len(points)
    best_inliers, best_count = None, 0
    best_m = best_b = 0.0
    for _ in range(n_iters):
        i, j = rng.choice(n, 2, replace=False)
        p1, p2 = points[i], points[j]
        if abs(p2[0] - p1[0]) < 1e-3:
            continue
        m = (p2[1] - p1[1]) / (p2[0] - p1[0])
        if abs(m) > slope_max:
            continue
        b = p1[1] - m * p1[0]
        d = np.abs(points[:, 1] - (m * points[:, 0] + b))
        inliers = d < dist_thresh
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
            best_m, best_b = m, b
    if best_inliers is None or best_count < max(10, int(0.3 * n)):
        return None
    inl = points[best_inliers]
    A = np.vstack([inl[:, 0], np.ones(len(inl))]).T
    m, b = np.linalg.lstsq(A, inl[:, 1], rcond=None)[0]
    return float(m), float(b)


def detect_shoulders(gray, face):
    """Detect both shoulder lines given face box."""
    H, W = gray.shape
    fx, fy, fw, fh = face
    chin_y = fy + fh
    roi_top = max(0, chin_y + int(0.10 * fh))
    roi_bot = min(H, chin_y + int(1.0 * fh))
    lateral = int(1.4 * fw)
    L_x1 = max(0, fx - lateral)
    L_x2 = max(0, fx + int(0.10 * fw))
    R_x1 = min(W, fx + fw - int(0.10 * fw))
    R_x2 = min(W, fx + fw + lateral)

    out = {'L_line': None, 'R_line': None,
           'L_tip': None, 'R_tip': None, 'mid': None,
           'L_roi': (L_x1, roi_top, L_x2, roi_bot),
           'R_roi': (R_x1, roi_top, R_x2, roi_bot)}

    for side, (x1, x2) in [('L', (L_x1, L_x2)), ('R', (R_x1, R_x2))]:
        if x2 - x1 < 30 or roi_bot - roi_top < 30:
            continue
        roi = gray[roi_top:roi_bot, x1:x2]
        pts = find_shirt_top_edge(roi)
        if len(pts) < 20:
            continue
        gpts = pts.copy()
        gpts[:, 0] += x1
        gpts[:, 1] += roi_top
        fit = ransac_line(gpts)
        if fit is None:
            continue
        m, b = fit
        out[f'{side}_line'] = (m, b, x1, x2)

    if out['L_line'] is not None:
        m, b, x1, x2 = out['L_line']
        out['L_tip'] = (x2, m * x2 + b)
    if out['R_line'] is not None:
        m, b, x1, x2 = out['R_line']
        out['R_tip'] = (x1, m * x1 + b)
    if out['L_tip'] is not None and out['R_tip'] is not None:
        Lx, Ly = out['L_tip']
        Rx, Ry = out['R_tip']
        out['mid'] = (0.5 * (Lx + Rx), 0.5 * (Ly + Ry))
    return out


# ============================================================================
# MAIN PIPELINE
# ============================================================================
def intensity_label(peak_drop):
    """Classify shrug intensity (in face-height units)."""
    if peak_drop < 0.025:
        return 'subtle'
    elif peak_drop < 0.050:
        return 'medium'
    return 'strong'


def events_count_so_far(events, frame_idx):
    return sum(1 for e in events if e['start_frame'] <= frame_idx)


def annotate(frame, record, is_shrug, ev_count, t):
    """Draw annotations on the frame in place."""
    H, W = frame.shape[:2]

    # Auto-scale font/banner to frame width so it fits any resolution
    fs = max(0.5, W / 1080.0)            # font scale
    bh = max(40, int(60 * fs))           # banner height
    th = max(1, int(2 * fs))             # text thickness

    banner_color = SHRUG_COLOR if is_shrug else (40, 40, 40)
    cv2.rectangle(frame, (0, 0), (W, bh), banner_color, -1)
    status = "SHRUG DETECTED" if is_shrug else "monitoring"
    text = f"t={t:5.2f}s  events={ev_count}  {status}"
    cv2.putText(frame, text, (15, int(bh * 0.7)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)

    if record['face'] is None:
        cv2.putText(frame, "NO FACE", (15, bh + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), th)
        return

    fx, fy, fw, fh = record['face']
    cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh),
                  HEAD_BOX_COLOR, LINE_THICK)
    label = f"{record['method']} {record['conf']:.2f}"
    cv2.putText(frame, label, (fx, max(20, fy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7 * fs, HEAD_BOX_COLOR, th)

    sh = record['shoulders']
    if sh is None:
        return

    line_col = SHRUG_COLOR if is_shrug else LINE_COLOR

    if DRAW_DEBUG_ROI:
        for key in ('L_roi', 'R_roi'):
            x1, y1, x2, y2 = sh[key]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 100, 0), 1)

    for key in ('L_line', 'R_line'):
        if sh[key] is None:
            continue
        m, b, x1, x2 = sh[key]
        y1 = int(m * x1 + b)
        y2 = int(m * x2 + b)
        cv2.line(frame, (x1, y1), (x2, y2), line_col, LINE_THICK + 1)

    if sh['mid'] is not None:
        mx, my = sh['mid']
        cv2.circle(frame, (int(mx), int(my)), max(6, int(10 * fs)), MID_COLOR, -1)


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"ERROR: video not found: {VIDEO_PATH}")
        sys.exit(1)

    print("Initializing face detectors ...")
    global dnn_net
    dnn_net = init_dnn()
    print(f"  CNN face detector: {'READY' if dnn_net is not None else 'NOT AVAILABLE (Haar only)'}")
    print("  Haar face detector: READY")

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\nVideo: {W}x{H} @ {fps:.1f}fps, {total} frames ({total/fps:.1f}s)")

    print("\nPASS 1: per-frame detection ...")
    records = []
    for fi in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        face, method, conf = detect_face(frame, gray)
        rec = {'face': face, 'method': method, 'conf': conf,
               'shoulders': None}
        if face is not None:
            rec['shoulders'] = detect_shoulders(gray, face)
        records.append(rec)

        if (fi + 1) % 100 == 0 or fi == total - 1:
            print(f"  frame {fi + 1}/{total}", flush=True)
    cap.release()

    print("\nBuilding shoulder-height signal ...")
    n = len(records)
    gap = np.full(n, np.nan)
    face_h = np.full(n, np.nan)
    for i, r in enumerate(records):
        if r['face'] is not None and r['shoulders'] is not None \
                and r['shoulders']['mid'] is not None:
            head_bot = r['face'][1] + r['face'][3]
            mid_y = r['shoulders']['mid'][1]
            gap[i] = mid_y - head_bot
            face_h[i] = r['face'][3]

    valid = ~np.isnan(gap)
    print(f"  Valid measurements: {valid.sum()}/{n} "
          f"({100 * valid.sum() / n:.1f}%)")

    med_fh = float(np.nanmedian(face_h)) if valid.any() else 1.0
    norm_gap = gap / med_fh
    x_idx = np.arange(n)
    norm_filled = np.interp(x_idx, x_idx[valid], norm_gap[valid])

    sw = max(3, int(SMOOTH_WINDOW_S * fps))
    if sw % 2 == 0:
        sw += 1
    smooth = np.convolve(norm_filled, np.ones(sw) / sw, mode='same')

    # Global baseline: lower-quartile of the smoothed signal
    # (most frames are neutral, so the 60th percentile of "gap" is a good neutral estimate)
    baseline = np.full(n, np.percentile(smooth, 50))
    # pad = bw // 2
    # padded = np.pad(smooth, (pad, pad), mode='edge')
    # baseline = np.zeros(n)
    # for i in range(n):
    #     baseline[i] = np.median(padded[i:i + bw])

    drop = baseline - smooth

    print("\nDetecting shrug events ...")
    above = drop > TRIGGER_DROP_FRAC
    events = []
    i = 0
    last_event_end = -1e9
    while i < n:
        if above[i]:
            j = i
            while j < n and above[j]:
                j += 1
            run_len = j - i
            if run_len >= MIN_EVENT_FRAMES:
                t0 = i / fps
                if t0 - last_event_end >= REFRACTORY_S:
                    peak_idx = i + int(np.argmax(drop[i:j]))
                    peak_drop = float(drop[peak_idx])
                    events.append({
                        'start_frame': i, 'end_frame': j - 1,
                        'peak_frame': peak_idx,
                        't_start': i / fps, 't_end': (j - 1) / fps,
                        't_peak': peak_idx / fps,
                        'peak_drop': peak_drop,
                        'intensity_label': intensity_label(peak_drop),
                    })
                    last_event_end = (j - 1) / fps
            i = j
        else:
            i += 1

    print(f"  Detected {len(events)} shrug events:")
    with open(EVENTS_FILE, 'w') as f:
        f.write("# Shoulder Shrug Events\n")
        f.write("# event_id  t_start  t_peak  t_end  peak_drop  intensity\n")
        for k, e in enumerate(events):
            line = (f"{k+1:3d}  {e['t_start']:6.2f}s  {e['t_peak']:6.2f}s  "
                    f"{e['t_end']:6.2f}s  {e['peak_drop']:.4f}  "
                    f"{e['intensity_label']}")
            print(f"    {line}")
            f.write(line + '\n')
    print(f"  Saved -> {EVENTS_FILE}")

    is_shrug = np.zeros(n, dtype=bool)
    for e in events:
        is_shrug[e['start_frame']:e['end_frame'] + 1] = True

    print("\nPASS 2: rendering annotated video ...")
    cap = cv2.VideoCapture(VIDEO_PATH)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (W, H))
    if not writer.isOpened():
        print("  ERROR: VideoWriter could not open output file.")
        sys.exit(1)

    if SHOW_PREVIEW:
        cv2.namedWindow('Shrug Detection', cv2.WINDOW_NORMAL)
        prev_w = min(W, PREVIEW_MAX_WIDTH)
        prev_h = int(H * prev_w / W)
        cv2.resizeWindow('Shrug Detection', prev_w, prev_h)

    for fi in range(n):
        ret, frame = cap.read()
        if not ret:
            break
        annotate(frame, records[fi], is_shrug[fi],
                 events_count_so_far(events, fi),
                 fi / fps)
        writer.write(frame)

        if SHOW_PREVIEW:
            disp = frame
            if W > PREVIEW_MAX_WIDTH:
                disp = cv2.resize(frame, (prev_w, prev_h))
            cv2.imshow('Shrug Detection', disp)
            # 1 ms wait keeps the window responsive; press 'q' to quit early
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("  (preview interrupted by user, finishing render)")
                # keep writing remaining frames without preview
                for fi2 in range(fi + 1, n):
                    ret2, fr2 = cap.read()
                    if not ret2:
                        break
                    annotate(fr2, records[fi2], is_shrug[fi2],
                             events_count_so_far(events, fi2),
                             fi2 / fps)
                    writer.write(fr2)
                break

        if (fi + 1) % 200 == 0 or fi == n - 1:
            print(f"  frame {fi + 1}/{n}", flush=True)

    if SHOW_PREVIEW:
        cv2.destroyAllWindows()
    cap.release()
    writer.release()
    print(f"  Saved -> {OUTPUT_VIDEO}")
    print("\nDONE.")


if __name__ == '__main__':
    main()