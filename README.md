# Small Moving Vehicle Detection & Tracking

## 1. Setup & Quickstart

```
conda create -n detect_track python=3.11 -y
conda activate detect_track
pip install -r requirements.txt

# 1. Standardize raw clip to 1280x720 @ 10 FPS (>= 30 seconds)
python prepare_video.py --input raw_traffic.mp4 --output input_720p_10fps.mp4

# 2. Run detector + custom tracker + benchmark
python main.py --video input_720p_10fps.mp4 --output output_tracked.mp4

```

## 2. Definitions & Assumptions

* **Small Target:** Two-wheelers (`bicycle`, `motorcycle`) whose bounding-box width and height are $\le 45\text{ px}$ in a $1280\times 720$ frame (capturing the $\approx 40\times 40\text{ px}$ regime plus minor detector padding).

* **Moving Target:** A track must achieve at least **3 consecutive/associated hits**, a net centroid displacement of $\ge 18.0\text{ px}$ from its birth position, and an estimated Kalman speed of $\ge 3.0\text{ px/frame}$ ($30\text{ px/sec}$ at 10 FPS). Parked or idling two-wheelers remain in `Tentative` state and never receive an active Track ID.

* **Video Source:** Open-source high-angle urban traffic footage downloaded from the web (elevated footbridge perspective containing dense two-wheeler traffic, truck occlusions, and stationary roadside vehicles; standardized to $1280\times 720$ at 10 FPS, 450 frames / 45.0 seconds).

## 3. Detection Strategy (Small-Object Problem)

* **Model:** Pretrained `YOLO11s` exported to **OpenVINO** (`FP32`) for native Intel CPU acceleration.

* **High-Resolution Inference (`imgsz=1280`):** Standard $640\times 640$ downscaling shrinks a $36\times 36\text{ px}$ motorbike to $18\times 18\text{ px}$, losing critical rider-wheel features. Running inference at native $1280\text{ px}$ width preserves small-object spatial detail in a single forward pass without the $4\times$ latency penalty of multi-tile slicing on CPU.

## 4. Custom Tracker Architecture (`tracker.py`)

Built from scratch using only `numpy` and `scipy`:

* **Motion Model:** 6-state Constant-Velocity Kalman Filter $\mathbf{x} = [c_x, c_y, w, h, v_x, v_y]^T$ with $\Delta t = 1$ frame. On the second hit, velocity $(v_x, v_y)$ is bootstrapped directly from observed displacement so linear prediction immediately bridges large 10 FPS inter-frame jumps.

* **Association Cost:** Solved globally via `scipy.optimize.linear_sum_assignment` (Hungarian algorithm) over a composite cost within a dynamic gating radius $R = \max(55, 2.2\sqrt{w^2+h^2} + 12 \cdot t_{\text{lost}})$:
  

  $$
  C = 0.55 \cdot \frac{d_{\text{center}}}{R} + 0.25 \cdot \frac{1 - \text{GIoU}}{2} + 0.20 \cdot \min\left(1, 0.4\left\vert{}\ln\frac{A_{\text{det}}}{A_{\text{trk}}}\right\vert{}\right)
  $$

* **Birth & Death Policy:** `Tentative` $\rightarrow$ `Confirmed` (once $\ge 3$ hits and moving) $\rightarrow$ `Lost` (coasts via Kalman prediction for up to 2 visible frames and 6 internal frames during occlusion) $\rightarrow$ `Deleted`.

## 5. Measured Throughput & Hardware

* **Hardware:** Intel Core i5 12th Gen P-Series CPU (`Intel64 Family 6 Model 154 Stepping 3`, CPU inference via OpenVINO)

* **Sequence Evaluated:** 450 frames (45.0 seconds at $1280\times 720$, 10 FPS; 60 unique moving vehicle IDs tracked)

* **Detector Latency:** 215.61 ms/frame

* **Tracker Latency:** 1.54 ms/frame (\~649 FPS tracking-only overhead)

* **End-to-End Throughput:** 4.61 FPS

## 6. Known Failure Modes & Next-Week Fixes

1. **Heavy Multi-Vehicle Occlusion at 10 FPS:** When two motorbikes cross paths while obscured by a bus/truck for $> 6$ frames ($> 0.6\text{ s}$), linear constant-velocity prediction drifts and can trigger an ID switch upon reappearance. *Fix:* Add lightweight HSV/HOG color-histogram appearance embeddings into the association cost matrix.

2. **Perspective Scale Distortion Near Bottom vs. Top of Frame:** A fixed $18\text{ px}$ displacement threshold is stricter for distant bikes near the horizon ($30\text{ px}$ tall) than close bikes near the bottom edge ($140\text{ px}$ tall). *Fix:* Normalize the motion threshold by bounding-box height (e.g., displacement $\ge 0.6 \times h$).

3. **Sharp Turning / U-Turn Maneuvers:** Constant-velocity kinematics assume straight-line motion over $\Delta t = 0.1\text{ s}$, causing prediction overshoot during sharp intersection turns. *Fix:* Upgrade to an Interacting Multiple Model (IMM) or Constant Turn-Rate and Velocity (CTRV) filter.