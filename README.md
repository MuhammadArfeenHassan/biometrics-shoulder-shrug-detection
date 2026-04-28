# Shoulder Shrug Detection from Video

Biometrics course assignment (Purdue University Indianapolis, Spring 2026).

This pipeline watches a video of a person and detects every time they shrug their shoulders. It finds the face in each frame, traces both shoulders, tracks how far the shoulders sit below the head, and flags a shrug when that gap shrinks noticeably compared to the person's normal posture.

How it works:
1. **Face detection:** OpenCV's pre-trained ResNet-10 SSD face detector, with a Haar cascade (Viola–Jones) as a fallback.
2. **Shoulder lines:** for each side, take a region below the chin, threshold the shirt with Otsu, keep the largest blob, trace its top edge, and fit a line with RANSAC + least squares. The midpoint of the two shoulder tips is tracked.
3. **Shrug signal:** vertical distance from the bottom of the face to the shoulder midpoint, divided by face height so it doesn't depend on how close the person is to the camera. It's smoothed with a short moving average and compared to a rolling median baseline.
4. **Events:** a shrug is counted when the signal drops below baseline by more than a threshold for at least 4 frames, with a 1 second cooldown between events. Each event is labeled subtle, medium or strong by how big the drop is.

In the output video the head box is green and the shoulder lines are yellow, turning red with a "SHRUG DETECTED" label during a shrug.

## What's in here

| File | What it is |
|---|---|
| `shrug_detection.py` | The full pipeline |
| `IMG_0437_3.MP4` | Input video |
| `output_annotated.mp4` | Annotated output video |
| `events.txt` | Detected shrug events with start, peak, end, drop size and intensity |
| `deploy.prototxt`, `res10_300x300_ssd_iter_140000.caffemodel` | OpenCV DNN face detector model |
| `outputs/` | Early figures from my eigenfaces term project that ended up in this folder |

## Results

The script found 10 shrugs in the clip (see `events.txt`):

```
# event_id  t_start  t_peak  t_end  peak_drop  intensity
  1    0.00s    0.00s    1.00s  0.0698  strong
  2    3.20s    4.73s    6.37s  0.0805  strong
  3    8.97s    9.10s    9.37s  0.0587  strong
  4   19.57s   20.27s   20.70s  0.0722  strong
  5   23.63s   24.13s   25.27s  0.0386  medium
  6   29.67s   30.07s   31.30s  0.0286  medium
  7   32.33s   32.60s   32.70s  0.0412  medium
  8   45.97s   46.10s   49.33s  0.0467  medium
  9   52.17s   52.27s   52.27s  0.0249  subtle
 10   54.83s   55.40s   55.50s  0.0440  medium
```

## Running it

```bash
pip install numpy opencv-python
python shrug_detection.py
```

Set `VIDEO_PATH` near the top of the script to your video. If the face detector model files aren't in the folder, the script downloads them on first run (or falls back to the Haar cascade). Tuning knobs like `TRIGGER_DROP_FRAC`, `BASELINE_WINDOW_S` and `MIN_EVENT_FRAMES` are at the top too.
