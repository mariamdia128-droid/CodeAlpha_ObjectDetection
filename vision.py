import cv2
import time
from pathlib import Path
from queue import Empty, Full
from collections import defaultdict, deque, Counter
from ultralytics import YOLO


def analyze_source(
    source,
    stop_event,
    frame_queue,
    event_queue,
    settings
):

    camera = None
    final_status = "Finished"

    track_history = defaultdict(
        lambda: deque(maxlen=30)
    )

    last_seen = {}
    frame_number = 0

    try:

        # 1. Load YOLO Model
        model_path = Path(__file__).with_name(
            "yolo11n.pt"
        )

        model = YOLO(str(model_path))

        # Check if Stop Was Requested
        if stop_event.is_set():

            final_status = "Stopped"
            return

        # 2. Open Webcam or Video
        camera = cv2.VideoCapture(source)

        if not camera.isOpened():
            raise RuntimeError(
                "Cannot open the selected source."
            )

        is_webcam = isinstance(source, int)

        # 3. Optimize Detection Settings
        if is_webcam:

            camera.set(
                cv2.CAP_PROP_FRAME_WIDTH, 640
            )

            camera.set(
                cv2.CAP_PROP_FRAME_HEIGHT, 480
            )

            image_size = 320

        else:

            image_size = 640

        confidence_threshold = 0.35

        video_fps = camera.get(cv2.CAP_PROP_FPS)

        if not 0 < video_fps <= 240:
            video_fps = 30

        event_queue.put(("status", "Running"))

        # 4. Video Processing Loop
        while not stop_event.is_set():

            start_time = time.monotonic()

            success, frame = camera.read()

            if not success:
                break

            frame_number += 1

            options = settings.copy()

            # 5. Improved Detection and Tracking
            results = model.track(
                frame,
                persist=True,
                conf=confidence_threshold,
                tracker="bytetrack.yaml",
                imgsz=image_size,
                verbose=False
            )

            result = results[0]
            boxes = result.boxes

            object_counts = Counter()

            annotated = frame.copy()

            if boxes is not None:

                coordinates = (
                    boxes.xyxy.cpu().tolist()
                )

                classes = (
                    boxes.cls.int().cpu().tolist()
                )

                confidence = (
                    boxes.conf.cpu().tolist()
                )

                if boxes.id is not None:

                    ids = (
                        boxes.id.int().cpu().tolist()
                    )

                else:
                    ids = [None] * len(coordinates)

                for box, cls, score, track_id in zip(
                    coordinates,
                    classes,
                    confidence,
                    ids
                ):

                    # 6. Object Counting
                    name = model.names[cls]

                    object_counts[name] += 1

                    x1, y1, x2, y2 = map(int, box)

                    # Bounding Box Color
                    color = (
                        (255, 150, 0)
                        if cls == 0
                        else (0, 255, 150)
                    )

                    # 7. Object Label
                    label = name.title()

                    if (
                        options["ids"]
                        and track_id is not None
                    ):

                        label = (
                            f"ID {track_id} | {label}"
                        )

                    if options["confidence"]:
                        label += f" {score:.0%}"

                    # Draw Bounding Box
                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    # Draw Label
                    cv2.putText(
                        annotated,
                        label,
                        (max(0, x1), max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2
                    )

                    # 8. Motion Trails
                    if track_id is not None:

                        center = (
                            (x1 + x2) // 2,
                            (y1 + y2) // 2
                        )

                        track_history[
                            track_id
                        ].append(center)

                        last_seen[
                            track_id
                        ] = frame_number

                        if options["trails"]:

                            points = list(
                                track_history[track_id]
                            )

                            for i in range(
                                1, len(points)
                            ):

                                cv2.line(
                                    annotated,
                                    points[i - 1],
                                    points[i],
                                    (255, 200, 0),
                                    3
                                )

            # 9. Remove Old Tracks
            for track_id in list(last_seen):

                if (
                    frame_number
                    - last_seen[track_id] > 30
                ):

                    track_history.pop(
                        track_id, None
                    )

                    last_seen.pop(
                        track_id, None
                    )

            # 10. Convert OpenCV Image to RGB
            rgb_frame = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            )

            # 11. Send Latest Frame to GUI
            data = (
                rgb_frame,
                dict(object_counts)
            )

            try:

                frame_queue.put_nowait(data)

            except Full:

                try:
                    frame_queue.get_nowait()

                except Empty:
                    pass

                frame_queue.put_nowait(data)

            # 12. Control Video Playback Speed
            if not is_webcam:

                elapsed = (
                    time.monotonic() - start_time
                )

                stop_event.wait(
                    max(
                        0,
                        1 / video_fps - elapsed
                    )
                )

        if stop_event.is_set():
            final_status = "Stopped"

    except Exception as error:

        final_status = "Error"

        event_queue.put(
            ("error", str(error))
        )

    finally:

        # 13. Release Camera or Video
        if camera is not None:

            camera.release()

        event_queue.put(
            ("done", final_status)
        )