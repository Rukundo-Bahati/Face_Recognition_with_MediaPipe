# train.py
import os
import json
import cv2
import numpy as np

DATA_DIR = "data"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "lbph_model.xml")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")
IMG_SIZE = (160, 160)  # LBPH works on grayscale; size is recommendation

os.makedirs(MODEL_DIR, exist_ok=True)

def load_images_and_labels(data_dir):
    labels = {}
    images = []
    targets = []
    current_label_id = 0
    for person in sorted(os.listdir(data_dir)):
        person_dir = os.path.join(data_dir, person)
        if not os.path.isdir(person_dir):
            continue
        labels[current_label_id] = person
        for img_name in sorted(os.listdir(person_dir)):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, IMG_SIZE)
            images.append(gray)
            targets.append(current_label_id)
        current_label_id += 1
    return images, targets, labels

def train_and_save():
    images, targets, label_map = load_images_and_labels(DATA_DIR)
    if len(images) < 2:
        raise RuntimeError("Need at least two face images across labels to train.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(targets))
    recognizer.write(MODEL_PATH)
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump(label_map, f, indent=2)
    print("Trained and saved model to:", MODEL_PATH)
    print("Saved label_map to:", LABEL_MAP_PATH)

if __name__ == "__main__":
    train_and_save()
