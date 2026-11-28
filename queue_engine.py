import cv2
import numpy as np

def load_model():
    """Load YOLOv8 nano. The weights are downloaded by Ultralytics on first run."""
    try:
        from ultralytics import YOLO
        return YOLO("yolov8n.pt")
    except Exception as e:
        raise RuntimeError("Could not load YOLO. Install requirements and ensure internet is available for the first model download. Details: "+str(e))

class QueueAnalyzer:
    def __init__(self, model): self.model=model
    def analyze(self, frame, confidence=0.35, roi=None):
        h,w=frame.shape[:2]
        if roi is None: roi=(0,0,w,h)
        x1,y1,x2,y2=roi
        x1=max(0,min(w-1,x1)); x2=max(x1+1,min(w,x2))
        y1=max(0,min(h-1,y1)); y2=max(y1+1,min(h,y2))
        output=self.model.predict(frame,conf=confidence,classes=[0],verbose=False)[0]
        count=0
        if output.boxes is not None:
            for box in output.boxes:
                bx1,by1,bx2,by2=box.xyxy[0].cpu().numpy().astype(int)
                # Use bottom-center point as an approximation of where a person stands.
                px=int((bx1+bx2)/2); py=int(by2)
                inside=x1<=px<=x2 and y1<=py<=y2
                if inside:
                    count+=1
                    cv2.rectangle(frame,(bx1,by1),(bx2,by2),(40,190,80),2)
                    cv2.circle(frame,(px,py),4,(0,255,255),-1)
                else:
                    cv2.rectangle(frame,(bx1,by1),(bx2,by2),(130,130,130),1)
        overlay=frame.copy()
        cv2.rectangle(overlay,(x1,y1),(x2,y2),(0,220,120),3)
        cv2.putText(overlay,f"QUEUE ROI | People: {count}",(x1+8,max(25,y1+28)),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,220,120),2)
        return {"count":count,"frame":overlay}
