import argparse
import platform
import time
import cv2
import numpy as np

from detector import SmallVehicleDetector
from tracker import CustomSmallVehicleTracker


def id_to_color(track_id: int) -> tuple:
    np.random.seed(track_id * 37)
    return tuple(int(c) for c in np.random.randint(60, 255, size=3))


def run_pipeline(
    video_path: str,
    output_path: str,
    model_name: str = "yolo11s.pt",
    imgsz: int = 1280,
    use_openvino: bool = True,
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0

    detector = SmallVehicleDetector(
        model_name=model_name,
        imgsz=imgsz,
        use_openvino=use_openvino,
    )
    tracker = CustomSmallVehicleTracker(
        min_hits=3,
        max_lost_frames=6,
        min_net_displacement=18.0,
        min_speed_px=3.0,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    total_det_time = 0.0
    total_trk_time = 0.0
    unique_ids = set()

    print(f"[Pipeline] Processing {video_path} ({width}x{height} @ {fps:.1f} FPS)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        detections = detector.detect(frame)
        t1 = time.perf_counter()
        tracks = tracker.update(detections)
        t2 = time.perf_counter()

        total_det_time += t1 - t0
        total_trk_time += t2 - t1
        frame_count += 1

        annotated = frame.copy()

        for trk in tracks:
            tid = trk.track_id
            unique_ids.add(tid)

            x1, y1, x2, y2 = trk.bbox.astype(int)
            color = id_to_color(tid)
            dashed_coast = trk.time_since_update > 0

            thickness = 1 if dashed_coast else 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            pts = list(trk.history)
            for i in range(1, len(pts)):
                p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                p2 = (int(pts[i][0]), int(pts[i][1]))
                cv2.line(annotated, p1, p2, color, 2)

            size_tag = "S" if trk.is_small else "M"
            label = f"ID:{tid} [{size_tag}] {trk.speed_px_per_frame:.1f}px/f"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 2, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

        hud = f"Frame: {frame_count} | Active Moving Tracks: {len(tracks)} | Total Unique IDs: {len(unique_ids)}"
        cv2.rectangle(annotated, (8, 8), (620, 34), (20, 20, 20), -1)
        cv2.putText(annotated, hud, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        out.write(annotated)

    cap.release()
    out.release()

    total_time = total_det_time + total_trk_time
    avg_fps = frame_count / max(1e-6, total_time)
    det_ms = (total_det_time / max(1, frame_count)) * 1000.0
    trk_ms = (total_trk_time / max(1, frame_count)) * 1000.0

    print("\n--- Benchmark & Summary ---")
    print(f"Hardware         : {platform.processor() or platform.machine()}")
    print(f"Frames Processed : {frame_count}")
    print(f"Unique Moving IDs: {len(unique_ids)}")
    print(f"Detector Latency : {det_ms:.2f} ms/frame")
    print(f"Tracker Latency  : {trk_ms:.2f} ms/frame")
    print(f"End-to-End FPS   : {avg_fps:.2f} FPS")
    print(f"Output Saved To  : {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Small Moving Vehicle Detection & Tracking")
    parser.add_argument("--video", required=True, help="Path to 720p 10 FPS input video")
    parser.add_argument("--output", default="output_tracked.mp4", help="Annotated output video path")
    parser.add_argument("--model", default="yolo11s.pt", help="YOLO weights (e.g. yolo11n.pt, yolo11s.pt)")
    parser.add_argument("--imgsz", type=int, default=1280, help="Detector input resolution")
    parser.add_argument("--no-openvino", action="store_true", help="Disable OpenVINO export")
    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        output_path=args.output,
        model_name=args.model,
        imgsz=args.imgsz,
        use_openvino=not args.no_openvino,
    )
