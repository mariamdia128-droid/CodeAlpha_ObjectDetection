
import cv2
from ultralytics import YOLO


# 1. Load the AI Model

model = YOLO("yolo11n.pt")


# 2. Open the Webcam

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Cannot open webcam.")
    exit()


# 3. Real-Time Object Detection

try:

    while True:

        success, frame = camera.read()

        if not success:
            break

        # Detect objects

        results = model(
            frame,
            conf=0.5,
            verbose=False
        )

        # Draw bounding boxes and labels

        annotated_frame = results[0].plot()

        # Display the result

        cv2.imshow(
            "AI Object Detection",
            annotated_frame
        )

        # Press Q to exit

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    # Release resources

    camera.release()
    cv2.destroyAllWindows()
