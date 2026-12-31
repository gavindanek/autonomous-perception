# Autonomous Vehicle Perception Engine

This Python pipeline detects objects in recorded [KITTI driving footage](https://www.cvlibs.net/datasets/kitti/raw_data.php) using pretrained Ultralytics YOLO11 nano weights. It can play the original drive, overlay predictions in an OpenCV window, or save an annotated frame without opening a window.

The optional IoU tracker maintains object IDs across left-camera frames. Stereo depth is optional. Physical velocity estimation is planned. The project is for offline research and does not control a vehicle.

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

## Roadmap

| Stage | Planned work |
| --- | --- |
| Multi-object tracking | Measure ID switches and HOTA for both trackers on labeled sequences. |
| Stereo depth | Validate estimates against projected LiDAR measurements. |
| 3D motion | Estimate object positions and relative velocities, account for camera motion, and visualize tracks from above. |
| Scene understanding | Segment the road and predict short-term object trajectories. |
| Evaluation | Compare models and image resolutions on held-out sequences using detection mAP, tracking HOTA and ID switches, depth MAE and RMSE, latency, throughput, and memory use. |

## Dataset attribution

The driving images come from the [KITTI Raw dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php), sequence `2011_09_26_drive_0001_sync`. The [KITTI team](https://www.cvlibs.net/datasets/kitti/) publishes the data under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Bounding boxes, labels, and confidence scores overlaid by this project are YOLO predictions, not KITTI ground-truth annotations.

Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel Urtasun (2013). [Vision meets Robotics: The KITTI Dataset](https://doi.org/10.1177/0278364913491297). *The International Journal of Robotics Research*, 32(11), 1231–1237.
