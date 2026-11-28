import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detect people only (class 0)
    results = model.track(
        frame,
        classes=[0],
        persist=True,
        verbose=False
    )

    # Count detected people
    person_count = len(results[0].boxes)

    # Display detections
    annotated_frame = results[0].plot()

    cv2.putText(
        annotated_frame,
        f"People in queue: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("AI Smart Queue Predictor - YOLO", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()