import face_recognition
import cv2
import numpy as np
import csv
import os
from datetime import datetime

# Change working directory to the script's folder so CSV and photos resolve correctly
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

video_capture = cv2.VideoCapture(0)

# --- Load known faces ---
Dnyaneshwar_image = face_recognition.load_image_file("photos/Dnyaneshwar.jpg")
Dnyaneshwar_encoding = face_recognition.face_encodings(Dnyaneshwar_image)[0]

Dhananjay_image = face_recognition.load_image_file("photos/Dhananjay.jpg")
Dhananjay_encoding = face_recognition.face_encodings(Dhananjay_image)[0]

Aditya_image = face_recognition.load_image_file("photos/Aditya.jpeg")
Aditya_encoding = face_recognition.face_encodings(Aditya_image)[0]


Athara_image = face_recognition.load_image_file("photos/Athrava.jpeg")
Athara_encoding = face_recognition.face_encodings(Athara_image)[0]

known_faces_encodings = [
    Dnyaneshwar_encoding,
    Dhananjay_encoding,
    Aditya_encoding,
    Athara_encoding,
]

known_faces_names = [
    "Dnyaneshwar",
    "Dhananjay",
    "Aditya",
    "Atharv"
]

students = known_faces_names.copy()

face_locations = []
face_encodings = []
face_names = []
s = True

now = datetime.now()
current_date = now.strftime("%Y-%m-%d")

# Save CSV in the same folder as the script
csv_path = os.path.join(script_dir, current_date + '.csv')
f = open(csv_path, 'w+', newline='')
lnwriter = csv.writer(f)

print(f"Attendance system started. CSV saved to: {csv_path}")
print("Press 'q' to quit.")

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("Camera not accessible. Exiting.")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = small_frame[:, :, ::-1]

    if s:
        # Ensure array is C-contiguous uint8 (required by dlib-bin 20.x with numpy 2.x)
        rgb_small_frame = np.ascontiguousarray(rgb_small_frame, dtype=np.uint8)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        # NOTE: Don't pass face_locations to face_encodings — dlib-bin 20.x + numpy 2.x
        # has a pybind11 incompatibility when pre-computed landmarks are passed.
        # Calling without locations is slightly slower but fully compatible.
        face_encodings = face_recognition.face_encodings(rgb_small_frame)

        face_names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_faces_encodings, face_encoding)
            name = "Unknown"

            face_distance = face_recognition.face_distance(known_faces_encodings, face_encoding)
            best_match_index = np.argmin(face_distance)

            if matches[best_match_index]:
                name = known_faces_names[best_match_index]

            face_names.append(name)

            if name in known_faces_names:
                if name in students:
                    students.remove(name)
                    print(f"{name} marked present. Remaining: {students}")
                    current_time = now.strftime("%H-%M-%S")
                    lnwriter.writerow([name, current_time])
                    f.flush()

    # --- Draw bounding boxes and names on the frame ---
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale back up (we processed at 1/4 size)
        top    *= 4
        right  *= 4
        bottom *= 4
        left   *= 4

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        # Draw rectangle around face
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Draw filled label box
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

    # Show attendance status at top
    marked = [n for n in known_faces_names if n not in students]
    status_text = f"Present: {', '.join(marked) if marked else 'None'}"
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

    cv2.imshow("Attendance System - Press Q to quit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
f.close()
print("Done. Attendance saved to:", csv_path)
