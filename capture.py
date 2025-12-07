# capture.py
import cv2
import mediapipe as mp
import os
import time

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.6)

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def ensure_label_dir(label):
    path = os.path.join(DATA_DIR, label)
    os.makedirs(path, exist_ok=True)
    return path

def save_crop(img, bbox, path):
    h, w = img.shape[:2]

    x = int(bbox.xmin * w)
    y = int(bbox.ymin * h)
    w_box = int(bbox.width * w)
    h_box = int(bbox.height * h)

    # add padding
    pad = int(0.2 * max(w_box, h_box))
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + w_box + pad)
    y2 = min(h, y + h_box + pad)

    crop = img[y1:y2, x1:x2]
    cv2.imwrite(path, crop)

def main():
    label = input("Enter label (e.g. Alice): ").strip()
    total_images = int(input("How many images to capture? "))

    outdir = ensure_label_dir(label)
    start_count = len(os.listdir(outdir))

    cap = cv2.VideoCapture(0)
    print(f"\nCapturing {total_images} images for '{label}'...")
    print("Please hold your face inside the frame.\n")

    captured = 0
    time.sleep(1)  # small delay before starting

    while captured < total_images:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detector.process(rgb)

        if results.detections:
            det = results.detections[0]
            bbox = det.location_data.relative_bounding_box

            img_path = os.path.join(outdir, f"img_{start_count + captured:04d}.jpg")
            save_crop(frame, bbox, img_path)
            captured += 1

            print(f"Captured {captured}/{total_images}")

            # visual feedback
            h, w = frame.shape[:2]
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            w_box = int(bbox.width * w)
            h_box = int(bbox.height * h)
            cv2.rectangle(frame, (x,y), (x+w_box, y+h_box), (0,255,0), 2)

            cv2.imshow("Capturing...", frame)
            cv2.waitKey(100)  # small pause so camera can adjust

        else:
            cv2.putText(frame, "No face detected...", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.imshow("Capturing...", frame)
            cv2.waitKey(1)

    print("\nCapture complete!")
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
