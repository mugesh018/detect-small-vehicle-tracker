import os
from typing import List, Dict
import numpy as np
from ultralytics import YOLO


class SmallVehicleDetector:
    """
    Detects small two-wheelers (bicycles & motorbikes) at high inference resolution (1280px)
    using OpenVINO acceleration for Intel CPUs.
    """

    # COCO class IDs: 1 = bicycle, 3 = motorcycle
    TARGET_CLASSES = {1: "bicycle", 3: "motorbike"}

    def __init__(
        self,
        model_name: str = "yolo11s.pt",
        imgsz: int = 1280,
        conf_thresh: float = 0.22,
        iou_thresh: float = 0.45,
        max_box_area: int = 160 * 160,
        use_openvino: bool = True,
    ):
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.max_box_area = max_box_area

        if use_openvino:
            ov_dir = model_name.replace(".pt", "_openvino_model")
            if not os.path.exists(ov_dir):
                print(f"[Detector] Exporting {model_name} to OpenVINO (imgsz={imgsz}) for Intel CPU...")
                base_model = YOLO(model_name)
                base_model.export(format="openvino", imgsz=imgsz, half=False)
            self.model = YOLO(ov_dir, task="detect")
        else:
            self.model = YOLO(model_name)

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Returns a list of detections:
        [{"bbox": np.array([x1, y1, x2, y2]), "conf": float, "class_name": str, "is_small": bool}, ...]
        """
        results = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            classes=list(self.TARGET_CLASSES.keys()),
            verbose=False,
        )

        detections = []
        if not results or results[0].boxes is None:
            return detections

        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(boxes, confs, clss):
            w = box[2] - box[0]
            h = box[3] - box[1]
            area = w * h
            if w < 6 or h < 6 or area > self.max_box_area:
                continue

            detections.append(
                {
                    "bbox": box.astype(np.float32),
                    "conf": float(conf),
                    "class_name": self.TARGET_CLASSES.get(cls_id, "two-wheeler"),
                    "is_small": bool(w <= 45 and h <= 45),
                }
            )

        return detections
