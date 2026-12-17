from collections import deque
from typing import List, Dict, Optional
import numpy as np
from scipy.optimize import linear_sum_assignment


def xyxy_to_cxcywh(bbox: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1], dtype=np.float32)


def cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = state[:4]
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)


def compute_giou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    iou = inter / union

    cx1, cy1 = min(ax1, bx1), min(ay1, by1)
    cx2, cy2 = max(ax2, bx2), max(ay2, by2)
    c_area = max(1e-6, (cx2 - cx1) * (cy2 - cy1))
    return iou - (c_area - union) / c_area


class KalmanBoxTracker:
    """
    6-state Constant-Velocity Kalman Filter: [cx, cy, w, h, vx, vy].
    Tailored for 10 FPS video where inter-frame displacement can exceed bounding-box width.
    """

    def __init__(self, bbox: np.ndarray, class_name: str, is_small: bool):
        z = xyxy_to_cxcywh(bbox)
        self.x = np.array([z[0], z[1], z[2], z[3], 0.0, 0.0], dtype=np.float32)

        # State transition matrix (dt = 1 frame)
        self.F = np.eye(6, dtype=np.float32)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0

        # Measurement matrix
        self.H = np.zeros((4, 6), dtype=np.float32)
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = self.H[3, 3] = 1.0

        # Initial covariance: high uncertainty on initial velocity (unknown at birth)
        self.P = np.diag([15.0, 15.0, 15.0, 15.0, 150.0, 150.0]).astype(np.float32)

        # Process & measurement noise tuned for small vehicles at 10 FPS
        self.Q = np.diag([4.0, 4.0, 2.0, 2.0, 25.0, 25.0]).astype(np.float32)
        self.R = np.diag([9.0, 9.0, 12.0, 12.0]).astype(np.float32)

        self.track_id: Optional[int] = None
        self.state: str = "Tentative"  # Tentative -> Confirmed -> Lost -> Deleted
        self.hits: int = 1
        self.age: int = 1
        self.time_since_update: int = 0
        self.class_name: str = class_name
        self.is_small: bool = is_small

        self.history: deque = deque(maxlen=15)
        self.history.append(z[:2].copy())
        self.birth_center: np.ndarray = z[:2].copy()

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return cxcywh_to_xyxy(self.x)

    def update(self, bbox: np.ndarray, class_name: str, is_small: bool) -> None:
        z = xyxy_to_cxcywh(bbox)
        # Bootstrap velocity estimate on 2nd hit so Kalman velocity converges immediately at 10 FPS
        if self.hits == 1:
            self.x[4] = z[0] - self.x[0]
            self.x[5] = z[1] - self.x[1]

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        I = np.eye(6, dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P

        self.hits += 1
        self.time_since_update = 0
        self.class_name = class_name
        self.is_small = is_small
        self.history.append(self.x[:2].copy())

    @property
    def speed_px_per_frame(self) -> float:
        return float(np.hypot(self.x[4], self.x[5]))

    @property
    def net_displacement(self) -> float:
        return float(np.linalg.norm(self.x[:2] - self.birth_center))

    @property
    def bbox(self) -> np.ndarray:
        return cxcywh_to_xyxy(self.x)


class CustomSmallVehicleTracker:
    """
    Custom Multi-Object Tracker with:
      - Constant-velocity Kalman prediction
      - Motion-aware normalized distance + scale + GIoU association cost
      - Stationary-vehicle suppression (parked two-wheelers never graduate to Confirmed)
    """

    def __init__(
        self,
        min_hits: int = 3,
        max_lost_frames: int = 6,
        min_net_displacement: float = 18.0,
        min_speed_px: float = 3.0,
        max_assoc_cost: float = 1.35,
    ):
        self.min_hits = min_hits
        self.max_lost_frames = max_lost_frames
        self.min_net_displacement = min_net_displacement
        self.min_speed_px = min_speed_px
        self.max_assoc_cost = max_assoc_cost

        self.tracks: List[KalmanBoxTracker] = []
        self._next_id: int = 1

    def _compute_cost_matrix(
        self, tracks: List[KalmanBoxTracker], detections: List[Dict]
    ) -> np.ndarray:
        cost_matrix = np.full((len(tracks), len(detections)), 1e5, dtype=np.float32)

        for t_idx, trk in enumerate(tracks):
            pred_box = trk.bbox
            pred_cx, pred_cy, pred_w, pred_h = trk.x[:4]
            diag = np.hypot(pred_w, pred_h)
            gate_radius = max(55.0, 2.2 * diag + 12.0 * trk.time_since_update)

            for d_idx, det in enumerate(detections):
                det_box = det["bbox"]
                det_cx, det_cy, det_w, det_h = xyxy_to_cxcywh(det_box)

                dist = np.hypot(det_cx - pred_cx, det_cy - pred_cy)
                if dist > gate_radius:
                    continue

                norm_dist = dist / gate_radius
                scale_diff = abs(np.log((det_w * det_h + 1e-6) / (pred_w * pred_h + 1e-6)))
                scale_cost = min(1.0, scale_diff * 0.4)

                giou = compute_giou(pred_box, det_box)
                giou_cost = 0.5 * (1.0 - giou)

                total_cost = 0.55 * norm_dist + 0.25 * giou_cost + 0.20 * scale_cost
                cost_matrix[t_idx, d_idx] = total_cost

        return cost_matrix

    def update(self, detections: List[Dict]) -> List[KalmanBoxTracker]:
        for trk in self.tracks:
            trk.predict()

        matched_det_indices = set()

        if self.tracks and detections:
            cost_matrix = self._compute_cost_matrix(self.tracks, detections)
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] <= self.max_assoc_cost:
                    det = detections[c]
                    self.tracks[r].update(det["bbox"], det["class_name"], det["is_small"])
                    matched_det_indices.add(c)

        for d_idx, det in enumerate(detections):
            if d_idx not in matched_det_indices:
                self.tracks.append(
                    KalmanBoxTracker(det["bbox"], det["class_name"], det["is_small"])
                )

        active_tracks: List[KalmanBoxTracker] = []
        confirmed_outputs: List[KalmanBoxTracker] = []

        for trk in self.tracks:
            if trk.state == "Tentative" and trk.time_since_update > 2:
                continue
            if trk.time_since_update > self.max_lost_frames:
                continue
            if trk.state == "Tentative" and trk.age > 20 and trk.net_displacement < self.min_net_displacement:
                continue

            if trk.state == "Tentative":
                is_moving = (
                    trk.net_displacement >= self.min_net_displacement
                    and trk.speed_px_per_frame >= self.min_speed_px
                )
                if trk.hits >= self.min_hits and is_moving:
                    trk.state = "Confirmed"
                    trk.track_id = self._next_id
                    self._next_id += 1
            elif trk.state in ("Confirmed", "Lost"):
                trk.state = "Lost" if trk.time_since_update > 0 else "Confirmed"

            active_tracks.append(trk)

            if trk.track_id is not None and trk.time_since_update <= 2:
                confirmed_outputs.append(trk)

        self.tracks = active_tracks
        return confirmed_outputs
