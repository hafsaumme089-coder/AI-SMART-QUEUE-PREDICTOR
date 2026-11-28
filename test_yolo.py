from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model.predict(
    source="test.jpg",
    classes=[0],
    conf=0.35,
    save=True
)

print("YOLO detection completed!")