import json
from types import SimpleNamespace

import cv2
import numpy as np

import scene
from perception.detection import Detection


def test_offline_export(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    for name in ("image_02", "image_03", "oxts"):
        (drive / name / "data").mkdir(parents=True)
    identity = "1 0 0 0 1 0 0 0 1"
    for name in ("imu_to_velo", "velo_to_cam"):
        (tmp_path / f"calib_{name}.txt").write_text(f"R: {identity}\nT: 0 0 0\n")
    (tmp_path / "calib_cam_to_cam.txt").write_text(
        f"R_rect_00: {identity}\nS_rect_02: 320 161\nS_rect_03: 320 161\n"
        "P_rect_02: 100 0 160 0 0 100 80 0 0 0 1 0\n"
        "P_rect_03: 100 0 160 -50 0 100 80 0 0 0 1 0\n")
    (drive / "image_02/timestamps.txt").write_text(
        "".join(f"2011-09-26 00:00:00.{i}00000000\n" for i in range(3)))
    image = np.random.default_rng(5).integers(0, 256, (161, 320, 3), dtype=np.uint8)
    for i in range(3):
        (drive / f"oxts/data/{i:010d}.txt").write_text("49 8 100 0 0 0")
        cv2.imwrite(str(drive / f"image_02/data/{i:010d}.png"), image)
        cv2.imwrite(str(drive / f"image_03/data/{i:010d}.png"), np.roll(image, -10, axis=1))
    box = Detection((180, 60, 220, 100), .9, 2, "car")
    monkeypatch.setattr(scene, "YoloDetector",
                        lambda *a, **kw: SimpleNamespace(detect=lambda frame: [box]))
    output = tmp_path / "scene"
    scene.run(SimpleNamespace(drive=drive, output=output, weights=drive / "image_02/timestamps.txt",
                              confidence=.25, device="cpu", size=320, evaluate=False))
    rows = [json.loads(line) for line in (output / "tracks.jsonl").read_text().splitlines()]
    assert rows[0]["objects"][0]["forecast_1s_m"] is None
    assert rows[2]["seconds"] == .2
    np.testing.assert_allclose(rows[2]["objects"][0]["forecast_1s_m"], [2, 0, 5], atol=.05)
    video = cv2.VideoCapture(str(output / "scene.mp4"))
    try:
        assert all(video.read()[0] for _ in range(3))
    finally:
        video.release()


def test_package_contains_only_application_sources(tmp_path):
    from zipfile import ZipFile
    from package_scene import build

    archive = tmp_path / "scene.pyz"
    build(archive)
    with ZipFile(archive) as app:
        files = set(app.namelist())
        assert {"__main__.py", "main.py", "perception/motion.py"} <= files
        assert all(name.endswith(".py") or name == "perception/" for name in files)
