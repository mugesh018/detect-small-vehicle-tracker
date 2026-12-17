import argparse
import cv2


def convert_to_720p_10fps(input_path: str, output_path: str, max_seconds: int = 45) -> None:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / src_fps

    if duration_sec < 30.0:
        print(f"WARNING: Source video is {duration_sec:.1f}s (< 30s requirement).")

    target_fps = 10.0
    target_size = (1280, 720)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, target_fps, target_size)

    frame_idx = 0
    written = 0
    next_capture_time = 0.0
    dt = 1.0 / target_fps

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = frame_idx / src_fps
        if current_time >= max_seconds:
            break

        if current_time + 1e-6 >= next_capture_time:
            resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            out.write(resized)
            written += 1
            next_capture_time += dt

        frame_idx += 1

    cap.release()
    out.release()
    print(f"Saved {output_path}: {written} frames ({written / target_fps:.1f}s) at 1280x720 @ 10 FPS.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert traffic video to 720p @ 10 FPS.")
    parser.add_argument("--input", required=True, help="Path to raw input video")
    parser.add_argument("--output", default="input_720p_10fps.mp4", help="Output path")
    parser.add_argument("--max-sec", type=int, default=45, help="Max clip duration in seconds")
    args = parser.parse_args()
    convert_to_720p_10fps(args.input, args.output, args.max_sec)
