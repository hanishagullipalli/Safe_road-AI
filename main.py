
import cv2
from ultralytics import YOLO

print("Loading SafeRoad AI...")

# Load YOLO model
model = YOLO("yolov8n.pt")

video_path = "data/sample_videos/traffic.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Video not found!")
    exit()

print("SafeRoad AI started!")

vehicle_classes = [
    "bicycle",
    "motorcycle",
    "car",
    "bus",
    "truck"
]

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video completed!")
        break

    frame = cv2.resize(frame, (640, 360))

    # Object tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        imgsz=640,
        conf=0.15,
        device="cpu",
        verbose=False,
        classes=[0, 1, 2, 3, 5, 7]
    )

    detections = []

    for result in results:

        for box in result.boxes:

            class_id = int(box.cls[0])
            name = model.names[class_id]

            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            # Get tracking ID
            track_id = None

            if box.id is not None:
                track_id = int(box.id[0].item())

            detections.append({
                "name": name,
                "confidence": confidence,
                "box": (x1, y1, x2, y2),
                "id": track_id
            })

    # ---------------- VEHICLE DETECTION ----------------

    for obj in detections:

        if obj["name"] in vehicle_classes:

            x1, y1, x2, y2 = obj["box"]

            # Draw vehicle bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Create label with ID
            if obj["id"] is not None:
                label = f'{obj["name"]} ID:{obj["id"]}'
            else:
                label = obj["name"]

            # Label background
            (text_w, text_h), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                2
            )

            cv2.rectangle(
                frame,
                (x1, max(0, y1 - text_h - 12)),
                (x1 + text_w + 6, y1),
                (0, 255, 0),
                -1
            )

            # Display label
            cv2.putText(
                frame,
                label,
                (x1 + 3, max(text_h, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2
            )

    # ---------------- PEDESTRIAN DETECTION ----------------

    for obj in detections:

        if obj["name"] == "person":

            px1, py1, px2, py2 = obj["box"]

            person_center_x = (px1 + px2) // 2
            person_center_y = (py1 + py2) // 2

            on_vehicle = False

            # Check whether person is inside a vehicle box
            for vehicle in detections:

                if vehicle["name"] in vehicle_classes:

                    vx1, vy1, vx2, vy2 = vehicle["box"]

                    if (
                        vx1 <= person_center_x <= vx2
                        and vy1 <= person_center_y <= vy2
                    ):
                        on_vehicle = True
                        break

            # Draw only standalone pedestrians
            if not on_vehicle:

                cv2.rectangle(
                    frame,
                    (px1, py1),
                    (px2, py2),
                    (255, 0, 0),
                    2
                )

                if obj["id"] is not None:
                    person_label = f'person ID:{obj["id"]}'
                else:
                    person_label = "person"

                (text_w, text_h), baseline = cv2.getTextSize(
                    person_label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    2
                )

                cv2.rectangle(
                    frame,
                    (px1, max(0, py1 - text_h - 12)),
                    (px1 + text_w + 6, py1),
                    (255, 0, 0),
                    -1
                )

                cv2.putText(
                    frame,
                    person_label,
                    (px1 + 3, max(text_h, py1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

    # Show video
    cv2.imshow("SafeRoad AI - Object Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stopped by user!")
        break

cap.release()
cv2.destroyAllWindows()

print("SafeRoad AI stopped!")