"""KITTI transforms use column vectors. Camera axes are right, down, forward."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _matrix(path: Path, key: str, shape: tuple[int, ...]) -> np.ndarray:
    for line in path.read_text().splitlines():
        name, _, values = line.partition(":")
        if name == key:
            result = np.array(values.split(), float).reshape(shape)
            if np.isfinite(result).all():
                return result
    raise ValueError(f"Missing or invalid {key} in {path}")


def rigid(path: Path) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = _matrix(path, "R", (3, 3))
    transform[:3, 3] = _matrix(path, "T", (3,))
    return transform


class Camera:
    def __init__(self, date: Path):
        path = date / "calib_cam_to_cam.txt"
        projection = _matrix(path, "P_rect_02", (3, 4))
        self.k = projection[:, :3]
        self.inverse = np.linalg.inv(self.k)
        rect = np.eye(4)
        rect[:3, :3] = _matrix(path, "R_rect_00", (3, 3))
        rect[:3, 3] = self.inverse @ projection[:, 3]
        self.from_lidar = rect @ rigid(date / "calib_velo_to_cam.txt")
        self.to_imu = np.linalg.inv(self.from_lidar @ rigid(date / "calib_imu_to_velo.txt"))

    def position(self, center: tuple[float, float], depth: float) -> np.ndarray:
        return self.inverse @ np.array([*center, 1.]) * depth

    def project(self, points: np.ndarray) -> np.ndarray:
        """LiDAR XYZ rows to left image (u, v, Z). Discard points behind camera."""
        xyz = points @ self.from_lidar[:3, :3].T + self.from_lidar[:3, 3]
        uvz = xyz[xyz[:, 2] > 0] @ self.k.T
        uvz[:, :2] /= uvz[:, 2:]
        return uvz


class Poses:
    """Local metric Mercator coordinates anchored at the first IMU sample."""

    def __init__(self, drive: Path, camera: Camera):
        self.camera = camera
        self.folder = drive / "oxts/data"
        times = np.array((drive / "image_02/timestamps.txt").read_text().splitlines(),
                         dtype="datetime64[ns]")
        if not times.size or np.isnat(times).any() or np.any(times[1:] <= times[:-1]):
            raise ValueError("Expected increasing image timestamps")
        self.seconds = (times - times[0]) / np.timedelta64(1, "s")
        first = self._packet(0)
        self.scale = np.cos(np.radians(first[0])) * 6378137
        self.origin = self._translation(first)

    def _packet(self, index: int) -> np.ndarray:
        packet = np.loadtxt(self.folder / f"{index:010d}.txt")
        if packet.size < 6 or not np.isfinite(packet[:6]).all():
            raise ValueError(f"Invalid OXTS packet {index}")
        return packet

    def _translation(self, packet: np.ndarray) -> np.ndarray:
        lat, lon = np.radians(packet[:2])
        return np.array([self.scale * lon, self.scale * np.arcsinh(np.tan(lat)), packet[2]])

    def at(self, index: int) -> tuple[float, np.ndarray]:
        packet = self._packet(index)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", packet[3:6]).as_matrix()
        pose[:3, 3] = self._translation(packet) - self.origin
        return float(self.seconds[index]), pose @ self.camera.to_imu
