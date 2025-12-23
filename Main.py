# face_dataset_recorder.py
#
# Requirements (install in your .venv):
#   pip install opencv-python numpy
#
# Tkinter is included with Python (no install needed)

import cv2
import time
from pathlib import Path
import tkinter as tk
from tkinter import simpledialog, messagebox

# ------------------ CONFIGURATION ------------------ #

DATASET_ROOT = "face_dataset"     # Main dataset folder
CAPTURE_DURATION = 10             # Seconds per person
SAVE_INTERVAL = 0.3               # Seconds between saved images
FACE_WIDTH = 224                  # Output face width
FACE_HEIGHT = 224                 # Output face height

# -------------------------------------------------- #


def ensure_dataset_root():
    path = Path(DATASET_ROOT)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_name(name: str) -> str:
    name = name.strip().replace(" ", "_")
    for ch in ['/', '\\', ':', '*', '?', '"', '<', '>', '|']:
        name = name.replace(ch, "_")
    return name


def get_person_name(root):
    root.update()
    name = simpledialog.askstring("Person Name", "Enter person name:")
    if not name:
        return None
    return sanitize_name(name)


def create_person_folder(root_path: Path, person_name: str) -> Path:
    person_path = root_path / person_name
    person_path.mkdir(parents=True, exist_ok=True)
    return person_path


def load_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Failed to load Haar cascade")
    return face_cascade


def detect_largest_face(gray, face_cascade):
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )
    if len(faces) == 0:
        return None
    return max(faces, key=lambda b: b[2] * b[3])


def save_face(frame, bbox, folder, name, idx):
    x, y, w, h = bbox
    h_img, w_img = frame.shape[:2]

    x, y = max(0, x), max(0, y)
    w, h = min(w, w_img - x), min(h, h_img - y)

    face = frame[y:y + h, x:x + w]
    if face.size == 0:
        return False

    face = cv2.resize(face, (FACE_WIDTH, FACE_HEIGHT))
    filename = folder / f"{name}_{idx:03d}.jpg"
    cv2.imwrite(str(filename), face)
    return True


def record_faces(name, folder, face_cascade):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Camera Error", "Cannot open camera")
        return 0

    start = time.time()
    last_save = start
    idx = 1
    saved = 0

    while True:
        if time.time() - start > CAPTURE_DURATION:
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        face = detect_largest_face(gray, face_cascade)
        if face is not None:
            x, y, w, h = face
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if time.time() - last_save >= SAVE_INTERVAL:
                last_save = time.time()
                if save_face(frame, face, folder, name, idx):
                    saved += 1
                    idx += 1

        remaining = max(0, int(CAPTURE_DURATION - (time.time() - start)))
        cv2.putText(frame, f"{name}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"Time: {remaining}s  Images: {saved}", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(frame, "Press Q to stop", (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Face Dataset Recorder", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    return saved


def main():
    root = tk.Tk()
    root.withdraw()

    dataset_root = ensure_dataset_root()
    face_cascade = load_face_detector()

    while True:
        name = get_person_name(root)
        if name is None:
            break

        folder = create_person_folder(dataset_root, name)
        count = record_faces(name, folder, face_cascade)

        messagebox.showinfo("Done", f"Saved {count} images for {name}")

        if not messagebox.askyesno("Continue", "Add another person?"):
            break

    root.destroy()


if __name__ == "__main__":
    main()
