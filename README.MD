# Autonomous Vehicle Perception Engine

This Python pipeline detects objects in recorded [KITTI driving footage](https://www.cvlibs.net/datasets/kitti/raw_data.php) using pretrained Ultralytics YOLO11 nano weights. It can play the original drive, overlay predictions in an OpenCV window, or save an annotated frame without opening a window.

The optional IoU tracker maintains object IDs across left-camera frames. Stereo depth is optional. The offline scene exporter adds metric motion, road candidates and a top-down view. The project is for offline research and does not control a vehicle.

## Quick start

### 1. Install dependencies

From the repository root, create a Python 3.12 environment. These commands use macOS or Linux.

```bash
python3.12 -m venv atp.env
source atp.env/bin/activate
python -m pip install -r requirements.txt
```

### 2. Add the driving sequence

Under **City** on the [KITTI download page](https://www.cvlibs.net/datasets/kitti/raw_data.php), select drive `2011_09_26_drive_0001` and download the synchronized, rectified data. Extract the archive into `data/` so the first frame has this path relative to the repository root.

```text
data/2011_09_26/2011_09_26_drive_0001_sync/image_02/data/0000000000.png
```

### 3. Run the detector

Start with a single frame to check the dataset path and model setup.

```bash
python main.py --snapshot
```

The first detection run downloads the weights unless `models/yolo11n.pt` already exists. The command prints a count by class and saves the first readable frame to `outputs/<frame_number>_yolo.jpg`. With the complete drive, the filename is `0000000000_yolo.jpg`. Running it again replaces the same image.

### 4. Play the drive

Playback requires a graphical desktop. Choose a command below and press **Q** in the video window to quit.

```bash
python main.py                                  # Original footage
python main.py --detect                         # CPU detection
python main.py --track                          # Last-box IoU baseline
python main.py --kalman                         # Motion-assisted tracking
python main.py --detect --device mps            # Apple Silicon GPU
python main.py --detect --confidence 0.5        # Filter out lower scores
```

`--kalman`, `--track`, `--snapshot` and `--detect` accept `--device` (default `cpu`) and `--confidence` (0 to 1, default 0.25). Plain playback skips model loading. The player targets 10 FPS by subtracting processing time from each 100 ms frame interval. Slower inference reduces playback speed.

## How a frame moves through the pipeline

[main.py](main.py) coordinates the following stages and reuses one model for the entire drive.

| Module | Responsibility |
| --- | --- |
| [frame_loader.py](perception/frame_loader.py) | Sorts KITTI filenames and decodes one BGR image at a time. Skips unreadable files and reports an error if none can be read. |
| [detector.py](perception/detector.py) | Runs YOLO, transfers predictions to the CPU in one batch, and returns a list of detections. An empty list means no boxes were retained. |
| [detection.py](perception/detection.py) | Stores each box, confidence score, class ID, and class name in an immutable `Detection`. Computes width, height, area, and center on demand. |
| [visualization.py](perception/visualization.py) | Draws boxes, class names, and scores on a copy of the image. Only the renderer rounds coordinates to whole pixels. |

Boxes use `(left, top, right, bottom)` in original image pixels. The origin is the top-left corner, with x increasing rightward and y increasing downward. For example, a box at `(320, 150, 510, 290)` is 190 pixels wide and 140 pixels tall, with center `(415, 220)`.

## Comparing detections across frames

[association.py](perception/association.py) compares boxes using intersection over union (IoU). Given two lists returned by the detector, `pairwise_iou(previous, current)` produces a matrix with one row per previous detection and one column per current detection. Empty frames keep their corresponding dimension at zero.

`iou(a, b)` compares a single pair. `iou_cost_matrix(previous, current)` returns one minus each overlap, so identical boxes cost 0 and disjoint boxes cost 1. These functions use geometry alone. With `--track`, [IoUTracker](perception/tracker.py) compares current detections with the last observed boxes. SciPy assigns same-class pairs with IoU of at least 0.3, maximizing match count first and total overlap second. New detections receive fresh IDs. Missing objects stay hidden and can recover their IDs after up to two missed frames. Fast motion, crossings and class changes can break identity continuity.

### Motion prediction

`--kalman` enables tracking on its own. Each track has a [Kalman filter](perception/kalman_filter.py) with state `[cx, cy, vx, vy]` in pixels and pixels per processed frame. Before assignment, the filter predicts a center using constant velocity. The tracker places the last observed width and height around that center and applies the same class and IoU thresholds as the baseline. Matched observations correct the estimate. Unmatched tracks predict through gaps but remain hidden. Playback draws the actual detections.

The filter assumes evenly spaced frames. Skipped files, abrupt turns, camera motion and rapid scale changes can cause mismatches. The initial noise settings are untuned. Image velocity does not measure physical vehicle speed.

## Stereo depth

Keep the synchronized right color images in `image_03/data` alongside `image_02/data`. Extract [KITTI calibration for September 26](https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_calib.zip) under `data/` so that `data/2011_09_26/calib_cam_to_cam.txt` exists. Use original rectified images. A missing right frame or mismatched size stops processing.

```bash
python main.py --depth --snapshot   # outputs/0000000000_depth.jpg
python main.py --depth --kalman     # tracked objects with depth
```

`--depth` enables detection. Playback pairs equal filenames. [StereoDepth](perception/stereo.py) uses OpenCV StereoSGBM with a 128-pixel disparity search. For the shared rectified intrinsics, optical-axis depth is `Z = focal_px * baseline_m / disparity_px`. The horizontal baseline comes from both projection matrices. Nonpositive or nonfinite disparities produce NaN.

Each label reports median Z over the central half of the box in each dimension. Fewer than half valid pixels yields N/A. This estimates forward depth, not Euclidean range. Nearby objects (roughly within 3 m), the left image margin, occlusions, distant objects and low-texture surfaces can give unreliable or missing values. Background pixels can bias the median.

## Tests

```bash
python -m pytest -q
```

The [association tests](tests/test_association.py) check known overlaps, matrix orientation, costs, and empty frames. The [detection tests](tests/test_detection.py) cover box geometry, invalid coordinates and scores, frame ordering, unreadable images, prediction conversion, empty results, and drawing without modifying the input. They use synthetic images and a simulated model, so they run without KITTI, weights, or a GPU.

## Export a complete scene

Use the synchronized raw drive with both color cameras, `image_02/timestamps.txt`, and `oxts/data`. Extract all three date calibration files from the calibration archive above. Run from the repository root with local YOLO weights. Each run needs a new output directory.

```bash
python scene.py --output outputs/demo
python scene.py --evaluate --size 640 --output outputs/benchmark640
python scene.py --evaluate --size 416 --output outputs/benchmark416
```

Evaluation additionally requires `velodyne_points/data` and `tracklet_labels.xml` under the drive. Extract the [drive 0001 tracklets](https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0001/2011_09_26_drive_0001_tracklets.zip) under `data/`. These references are used only for scoring. Use `--drive` for another synchronized drive and `--weights` for a trusted local Ultralytics detector with COCO class names. Keep development and held-out drives separate. Change one setting at a time.

- **scene.mp4** shows observations on the left and a 10 m grid on the right. Orange arrows predict one second of motion in the current camera axes. Signed Vz is relative forward velocity in m/s. Negative means decreasing depth. The video uses the median capture interval, so missing frames compress playback.
- **tracks.jsonl** contains one record per readable left frame. Time is seconds from the first image timestamp. Each detection has pixel bounds, confidence, class, ID, XYZ in meters, two velocity vectors in m/s and a one-second forecast in meters. Missing estimates are JSON null.
- **report.json** records settings, timing, memory and optional accuracy metrics.

### Geometry and assumptions

[Camera geometry](perception/geometry.py) back-projects the box center at median stereo depth into rectified camera 02 coordinates. X points right, Y down, Z forward. This approximates a visible point on the object. It can move as the detected box changes. The camera-to-IMU transform includes the offset between cameras 00 and 02. Synchronized OXTS roll, pitch, yaw and locally scaled Mercator translations place observations in a common world frame.

[Motion estimation](perception/motion.py) takes median pairwise slopes over up to 0.6 seconds with at least three valid samples. Gaps over 0.35 seconds reset history. Relative motion differentiates camera coordinates. Compensated motion differentiates world coordinates and rotates the velocity into current camera axes. Forecasts assume constant world velocity with the viewing frame fixed at the present pose. ID switches, depth jitter, abrupt turns and GPS errors can produce large errors.

[Road segmentation](perception/scene_view.py) marks a central connected region of low-texture stereo points near the expected 1.65 m camera height, between 3 and 45 m ahead. This geometric baseline may include flat sidewalks and miss markings, steep roads or textured surfaces. Road and forecast accuracy have not been established.

### Development measurements

KITTI Raw 2011-09-26 drive 0001, 108 frames, Apple M2 CPU, Python 3.12, YOLO11n, confidence 0.25, Ultralytics 8.4.254, PyTorch 2.16.0, OpenCV 5.1.0. One run per detector size, original stereo resolution in both. This sequence was used during development.

| Input size | Car AP50 | Car mAP | HOTA IoU / Kalman | ID switches IoU / Kalman | Median / p95 ms | Export FPS | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 640 | 0.743 | 0.397 | 0.535 / 0.547 | 7 / 6 | 120.1 / 141.4 | 6.85 | 381.2 |
| 416 | 0.585 | 0.292 | 0.478 / 0.492 | 6 / 5 | 111.5 / 141.0 | 7.25 | 368.8 |

[Evaluation](perception/evaluation.py) projects raw Car cuboids with truncation 0 or 1 and all corners in front of the camera. Boxes are clipped to the image. Scores use only car predictions above the configured threshold. AP averages interpolated precision at 101 recall levels. Single-class mAP averages IoU 0.50 through 0.95 in 0.05 steps. HOTA averages 19 thresholds with global ID alignment. ID switches compare consecutive successful matches per label at IoU 0.5, including across gaps. These are local diagnostics, not official KITTI leaderboard scores. The smaller input produced fewer detections, which can also reduce switch counts.

Stereo depth MAE was 1.56 m and RMSE was 6.64 m on 1,864,707 valid samples out of 2,061,273 projected LiDAR pixels between 3 and 80 m. Scoring uses the nearest return at each rounded pixel and excludes missing estimates. This measures pixel depth, not object-center error. Time offsets and occlusions can affect results.

Processing latency spans right-image loading through rendering, including the first inference but excluding left decoding, scoring and output. Export FPS uses the frame loop including decoding, scoring accumulation and file writes, excluding initialization and final metric reduction. Peak RSS covers the process on macOS or Linux. GPU memory is unmeasured.

### Held-out comparison

Drive 0002 from 2011-09-26 was reserved for a single comparison with the same CPU, pipeline and confidence threshold. Each configuration processed 77 frames in a separate process. There was only **one annotated car across 11 frames**. A single missed object or extra detection can substantially move these scores. Treat them as a small reproducibility check. The results cannot establish a general model ranking.

| Weights | Size | Car predictions | AP50 | mAP | HOTA IoU / Kalman | Switches IoU / Kalman | Median / p95 ms | Export FPS | RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| yolo11n | 416 | 8 | 0.522 | 0.391 | 0.370 / 0.370 | 1 / 1 | 107.6 / 114.9 | 7.75 | 409.3 |
| yolo11n | 640 | 38 | 0.768 | 0.602 | 0.469 / 0.469 | 0 / 0 | 119.5 / 124.7 | 7.02 | 402.5 |
| yolov8n | 416 | 8 | 0.507 | 0.310 | 0.345 / 0.345 | 1 / 1 | 107.6 / 110.8 | 7.71 | 396.4 |
| yolov8n | 640 | 41 | 0.624 | 0.453 | 0.432 / 0.432 | 0 / 0 | 120.7 / 130.6 | 6.94 | 433.9 |

Both models used identical full-resolution stereo. Depth MAE was 0.916 m and RMSE was 3.528 m on 1,325,622 of 1,459,620 reference pixels. To reproduce, use the [synchronized drive](https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0002/2011_09_26_drive_0002_sync.zip), [tracklets](https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/2011_09_26_drive_0002/2011_09_26_drive_0002_tracklets.zip) and [YOLOv8n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt). Run the evaluation commands with `--drive data/2011_09_26/2011_09_26_drive_0002_sync`, `--weights models/yolov8n.pt` or `--weights models/yolo11n.pt`, and distinct output folders. Use a fresh drive for future held-out comparisons after changing settings.

### Offline deployment

Run `python package_scene.py` to create `outputs/scene.pyz`. Copy the archive and requirements file to a Python 3.12 environment with the dependencies installed. Keep data and trusted weights separate. Run `python scene.pyz --drive PATH_TO_SYNC_DRIVE --weights PATH_TO_WEIGHTS --output results`. The date calibration files belong one directory above the drive. No GUI or server is needed.

## Dataset attribution

The driving images come from the [KITTI Raw dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php), sequence `2011_09_26_drive_0001_sync`. The [KITTI team](https://www.cvlibs.net/datasets/kitti/) publishes the data under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Bounding boxes, labels, and confidence scores overlaid by this project are YOLO predictions, not KITTI ground-truth annotations.

Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel Urtasun (2013). [Vision meets Robotics: The KITTI Dataset](https://doi.org/10.1177/0278364913491297). *The International Journal of Robotics Research*, 32(11), 1231–1237.
