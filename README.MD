# Autonomous Vehicle Perception Engine

A Python computer vision project for analyzing recorded driving scenes from the [KITTI Raw dataset](https://www.cvlibs.net/datasets/kitti/raw_data.php). The goal is to combine stereo camera images and vehicle motion data to estimate where nearby road users are and how they move.

The project runs offline and is intended for research. It does not control a vehicle.

## Current capabilities

The project is in the image processing phase. [main.py](main.py) loads the first frame from the left color camera of KITTI drive `2011_09_26_drive_0001_sync`. It prints the image dimensions, data type, element count, and memory use, then displays the frame in an OpenCV window. After the window closes, the script converts the image from BGR to RGB in memory.

## Quick start

Use Python 3.12 on a machine with a graphical desktop. From the repository root, create a virtual environment and install the two packages used by the current script.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy opencv-python
```

Under **City** on the [KITTI download page](https://www.cvlibs.net/datasets/kitti/raw_data.php), select drive `2011_09_26_drive_0001` and download the synchronized, rectified data. Extract the archive into `data/` so the first frame has this path relative to the repository root.

```text
data/2011_09_26/2011_09_26_drive_0001_sync/image_02/data/0000000000.png
```

The script uses this fixed path. To inspect another frame, change the path passed to `cv2.imread()` in [main.py](main.py).

```bash
python main.py
```

The first frame should have shape `(375, 1242, 3)` and data type `uint8`. Click the **KITTI Driving Scene** window and press any key to close it and let the script finish.

## Roadmap

| Stage | Planned work |
| --- | --- |
| Image sequences | Read frames in chronological order, play back drives, and measure throughput. |
| Object detection | Establish a pretrained YOLO baseline for vehicles, pedestrians, and cyclists. |
| Multi-object tracking | Maintain object IDs across frames using Kalman filters and Hungarian assignment. |
| Stereo depth | Estimate depth from rectified stereo pairs and camera calibration data. |
| 3D motion | Estimate object positions and relative velocities, account for camera motion, and visualize tracks from above. |
| Scene understanding | Segment the road and predict short-term object trajectories. |
| Evaluation | Compare models and image resolutions on held-out sequences using detection mAP, tracking HOTA and ID switches, depth MAE and RMSE, latency, throughput, and memory use. |
