# predict.py
import cv2
import mediapipe as mp
import json
import os
import numpy as np

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lbph_model.xml")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")
IMG_SIZE = (160, 160)

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

if not os.path.exists(MODEL_PATH) or not os.path.exists(LABEL_MAP_PATH):
    raise FileNotFoundError("Model or label_map not found. Run train.py first.")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)
with open(LABEL_MAP_PATH, "r") as f:
    id2name = {int(k): v for k, v in json.load(f).items()}

def crop_and_prep(frame, bbox):
    h, w = frame.shape[:2]
    x = int(bbox.xmin * w)
    y = int(bbox.ymin * h)
    w_box = int(bbox.width * w)
    h_box = int(bbox.height * h)
    pad = int(0.2 * max(w_box, h_box))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + w_box + pad)
    y2 = min(h, y + h_box + pad)
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    return gray, (x1, y1, x2, y2)

def main():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(image_rgb)
        if results.detections:
            for det in results.detections:
                bbox = det.location_data.relative_bounding_box
                try:
                    face_img, (x1,y1,x2,y2) = crop_and_prep(frame, bbox)
                    label_id, confidence = recognizer.predict(face_img)
                    name = id2name.get(label_id, "Unknown")
                    text = f"{name} ({confidence:.1f})"
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                except Exception as e:
                    # handle any size/crop issues
                    print("Prediction skipped:", e)
        cv2.imshow("Predict - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
