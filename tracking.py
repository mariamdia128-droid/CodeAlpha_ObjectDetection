import cv2
from ultralytics import YOLO
from collections import defaultdict, deque, Counter

# 1. Load YOLO Model
model = YOLO("yolo11n.pt")

# 2. Store Tracking History
track_history = defaultdict(lambda: deque(maxlen=30))
last_seen = {}
frame_number = 0

# 3. Open Webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Cannot open webcam.")
    exit()

# 4. Optimize Camera Resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 5. Object Detection and Tracking
try:
    while True:

        success, frame = camera.read()

        if not success:
            break

        frame_number += 1

        results = model.track(
            frame,
            persist=True,
            conf=0.5,
            tracker="bytetrack.yaml",
            imgsz=320,
            verbose=False
        )

        annotated_frame = results[0].plot()

        boxes = results[0].boxes

        # 6. Motion Trails
        if boxes is not None and boxes.id is not None:

            coordinates = boxes.xywh.cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist()

            for box, track_id in zip(
                coordinates, track_ids
            ):

                x, y, w, h = box

                center = (int(x), int(y))

                track_history[track_id].append(center)
                last_seen[track_id] = frame_number

                points = list(track_history[track_id])

                for i in range(1, len(points)):

                    cv2.line(
                        annotated_frame,
                        points[i - 1],
                        points[i],
                        (255, 200, 0),
                        3
                    )

        # 7. Remove Old Tracking History
        for track_id in list(last_seen):

            if frame_number - last_seen[track_id] > 30:

                track_history.pop(track_id, None)
                last_seen.pop(track_id, None)

        # 8. Object Counting
        object_counts = Counter()

        if boxes is not None:

            class_ids = boxes.cls.int().cpu().tolist()

            for class_id in class_ids:

                class_name = model.names[class_id]

                object_counts[class_name] += 1

        total_objects = sum(object_counts.values())

        # 9. Create Statistics Panel
        height, width = annotated_frame.shape[:2]

        display_frame = cv2.copyMakeBorder(
            annotated_frame,
            0,
            0,
            0,
            260,
            cv2.BORDER_CONSTANT,
            value=(25, 25, 25)
        )

        panel_x = width + 15

        cv2.putText(
            display_frame,
            "LIVE STATISTICS",
            (panel_x, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display_frame,
            f"Total Objects: {total_objects}",
            (panel_x, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 150),
            2
        )

        cv2.putText(
            display_frame,
            f"Classes: {len(object_counts)}",
            (panel_x, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        # 10. Display Object Counts
        y_position = 155

        for name, count in object_counts.most_common():

            if y_position > height - 20:
                break

            cv2.putText(
                display_frame,
                f"{name.title()}: {count}",
                (panel_x, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1
            )

            y_position += 30

        # 11. Display Application
        cv2.imshow(
            "AI Object Detection and Tracking",
            display_frame
        )

        # 12. Press Q to Exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()