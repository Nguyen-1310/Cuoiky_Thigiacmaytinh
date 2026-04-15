import cv2
import os

os.makedirs("images", exist_ok=True)

cap = cv2.VideoCapture("videobiensoxe.mp4")

count = 0
saved = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # lấy mỗi 10 frame
    if count % 10 == 0:
        cv2.imwrite(f"images/frame_{saved}.jpg", frame)
        saved += 1

    count += 1

cap.release()
print("Saved:", saved)