# Autonomous Vehicle Perception Engine

A Python computer vision project for analyzing recorded driving scenes from the [KITTI Raw dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php). The goal is to combine stereo camera images and vehicle motion data to estimate where nearby road users are and how they move.

The project runs offline and is intended for research. It does not control a vehicle.

## Current capabilities

[main.py](main.py) plays the left color camera sequence from KITTI drive `2011_09_26_drive_0001_sync`. Optional YOLO11 nano inference draws bounding boxes, labels, and confidence scores for pretrained classes at a default confidence threshold of 0.25. Each frame is processed independently.

## Quick start

Use Python 3.12 on a machine with a graphical desktop. From the repository root, create a virtual environment and install the project dependencies.

```bash
python3.12 -m venv atp.env
source atp.env/bin/activate
python -m pip install -r requirements.txt
```

Under **City** on the [KITTI download page](https://www.cvlibs.net/datasets/kitti/raw_data.php), select drive `2011_09_26_drive_0001` and download the synchronized, rectified data. Extract the archive into `data/` so the first frame has this path relative to the repository root.

```text
data/2011_09_26/2011_09_26_drive_0001_sync/image_02/data/0000000000.png
```

Run one of these commands from the repository root.

```bash
python main.py                         # Original footage
python main.py --snapshot              # Save the first annotated frame
python main.py --detect                # CPU detection during playback
python main.py --detect --device mps   # Apple Silicon GPU
```

The first detection run needs internet access to download weights unless `models/yolo11n.pt` is already present. Snapshot mode writes `outputs/0000000000_yolo.jpg` for this drive. During playback, press Q in the video window to quit. Playback targets 10 FPS and slows down if processing exceeds 100 ms per frame.

## Detection pipeline

Use `python main.py --detect --confidence 0.5` to change the confidence threshold. Valid values range from 0 to 1. The same option works with `--snapshot`.

[Frame loading](perception/frame_loader.py) streams BGR images in filename order and skips unreadable files. The [detector](perception/detector.py) returns one [Detection](perception/detection.py) per retained box, or an empty list when nothing is detected. Each box stores floating-point left, top, right and bottom coordinates in original image pixels, with the origin at the top left. The [renderer](perception/visualization.py) draws on a copy and rounds coordinates only for display.

Run `python -m pytest -q` from the project root to test the pipeline without KITTI or model weights.

## Roadmap

| Stage | Planned work |
| --- | --- |
| Image sequences | Measure throughput across devices. |
| Object detection | Evaluate the pretrained detector on road users. |
| Multi-object tracking | Maintain object IDs across frames using Kalman filters and Hungarian assignment. |
| Stereo depth | Estimate depth from rectified stereo pairs and camera calibration data. |
| 3D motion | Estimate object positions and relative velocities, account for camera motion, and visualize tracks from above. |
| Scene understanding | Segment the road and predict short-term object trajectories. |
| Evaluation | Compare models and image resolutions on held-out sequences using detection mAP, tracking HOTA and ID switches, depth MAE and RMSE, latency, throughput, and memory use. |

## Dataset attribution

The driving images come from the [KITTI Raw dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php), sequence `2011_09_26_drive_0001_sync`. The [KITTI team](https://www.cvlibs.net/datasets/kitti/) publishes the data under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Bounding boxes, labels, and confidence scores overlaid by this project are YOLO predictions, not KITTI ground-truth annotations.

Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel Urtasun (2013). [Vision meets Robotics: The KITTI Dataset](https://doi.org/10.1177/0278364913491297). *The International Journal of Robotics Research*, 32(11), 1231–1237.
