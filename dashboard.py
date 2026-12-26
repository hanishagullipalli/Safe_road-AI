import math
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

VIDEO = "data/sample_videos/traffic.mp4"
HELMET_MODEL = Path("models/helmet.pt")  # optional custom model
VEHICLES = {"bicycle", "motorcycle", "car", "bus", "truck"}

st.set_page_config(page_title="SafeRoad AI", page_icon="🚦", layout="wide")
st.title("SafeRoad AI: live road risk monitor")

limit = st.sidebar.slider("Speed limit (km/h)", 20, 100, 40)
mpp = st.sidebar.slider("Metres per pixel (calibration)", 0.01, 0.20, 0.05, 0.01)
skip = st.sidebar.slider("Process every Nth frame", 1, 10, 1)
source = st.sidebar.radio("Video source", ["Video file", "Live camera"])
if source == "Video file":
    video = st.sidebar.text_input("Video path", VIDEO)
else:
    video = st.sidebar.text_input("Camera number or stream URL", "0").strip()
    if video.isdigit():
        video = int(video)
live = source == "Live camera"
start = st.sidebar.button("Start monitoring", type="primary")
st.sidebar.caption("Speeds are estimates from video, not radar readings.")

banner = st.empty()
cards = [c.empty() for c in st.columns(5)]
left, right = st.columns([3, 2])
screen = left.empty()
level = left.empty()  # risk level shown under the video
right.subheader("Risk score (0 to 100)")
graph = right.empty()
table = right.empty()

if not start:
    banner.info("Press Start monitoring in the sidebar.")
    st.stop()

cap = cv2.VideoCapture(video)
if not cap.isOpened():
    st.error(f"Could not open video source: {video}")
    st.stop()

fps = cap.get(cv2.CAP_PROP_FPS) or 25
model = YOLO("yolov8n.pt")
helmet_model = YOLO(str(HELMET_MODEL)) if HELMET_MODEL.exists() else None

history = defaultdict(lambda: deque(maxlen=15))  # id -> (time, x, y)
speeds, seen, fast = {}, set(), set()
risk_log = []
frame_no = 0
begin = time.time()

while True:
    if not cap.grab():
        break
    frame_no += 1
    if frame_no % skip:
        continue  # skipped frames are not decoded into images
    ret, frame = cap.retrieve()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))
    now = time.time() - begin if live else frame_no / fps
    result = model.track(frame, persist=True, tracker="bytetrack.yaml",
                         conf=0.15, imgsz=640, device="cpu", classes=[0, 1, 2, 3, 5, 7], verbose=False)[0]

    objs = []
    for box in result.boxes:
        name = model.names[int(box.cls[0])]
        tid = int(box.id[0]) if box.id is not None else None
        objs.append((name, tid, tuple(map(int, box.xyxy[0].tolist()))))

    pedestrians = 0
    current_fast = 0
    for name, tid, (x1, y1, x2, y2) in objs:
        label = f"{name} ID:{tid}" if tid is not None else name
        color = (0, 255, 0)
        if name == "person":
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            riding = any(
                n in VEHICLES and a <= cx <= c and b <= cy <= d
                for n, _, (a, b, c, d) in objs
            )
            if riding:
                continue
            pedestrians += 1
            color = (255, 0, 0)
        elif tid is not None:
            seen.add(tid)
            points = history[tid]
            points.append((now, (x1 + x2) / 2, y2))
            t0, px, py = points[0]
            if now - t0 >= 0.5:
                dist = math.hypot(points[-1][1] - px, points[-1][2] - py)
                speeds[tid] = dist * mpp / (now - t0) * 3.6
            if tid in speeds:
                label = f"{label} {speeds[tid]:.0f} km/h"
                if speeds[tid] > limit:
                    color = (0, 0, 255)
                    fast.add(tid)
                    current_fast += 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(12, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    no_helmet = None
    if helmet_model:
        no_helmet = 0
        for box in helmet_model(frame, conf=0.4, verbose=False)[0].boxes:
            cls = helmet_model.names[int(box.cls[0])].lower()
            if "no" in cls or "without" in cls:
                no_helmet += 1
                a, b, c, d = map(int, box.xyxy[0].tolist())
                cv2.rectangle(frame, (a, b), (c, d), (0, 0, 255), 2)
                cv2.putText(frame, "No helmet", (a, max(12, b - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    vehicles_now = sum(n in VEHICLES for n, _, _ in objs)
    risk = min(100, current_fast * 30 + pedestrians * 15
               + (no_helmet or 0) * 20 + vehicles_now * 3)
    risk_log.append({"Time (s)": round(now, 1), "Risk": risk})

    if current_fast and pedestrians:
        banner.error("DANGER: speeding vehicle near pedestrians")
    elif pedestrians:
        banner.warning(f"Pedestrian detected ({pedestrians}). Slow down.")
    elif current_fast:
        banner.warning("Overspeeding vehicle detected")
    else:
        banner.success("Road status normal")

    values = [
        ("Vehicles so far", len(seen)),
        ("Speeding vehicles", len(fast)),
        ("Pedestrians now", pedestrians),
        ("No helmet now", "N/A" if no_helmet is None else no_helmet),
        ("Risk score", risk),
    ]
    for card, (title, value) in zip(cards, values):
        card.metric(title, value)

    screen.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if risk >= 60:
        level.error(f"🔴 HIGH RISK ({risk}/100)")
    elif risk >= 30:
        level.warning(f"🟡 MEDIUM RISK ({risk}/100)")
    else:
        level.success(f"🟢 LOW RISK ({risk}/100)")
    if frame_no % (skip * 5) == 0:  # chart and table redraw less often
        graph.line_chart(pd.DataFrame(risk_log[-100:]), x="Time (s)", y="Risk")
        table.dataframe(
            pd.DataFrame(
                [{"Vehicle ID": i, "Est. km/h": round(speeds[i])} for i in sorted(fast)],
                columns=["Vehicle ID", "Est. km/h"],
            ),
            hide_index=True,
        )

cap.release()
st.success("Video stream ended")