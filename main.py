import cv2
import easyocr
import re
from ultralytics import YOLO

# ====== CONFIG ======
VIDEO_PATH = "videobiensoxe.mp4"
MODEL_PATH = "best.pt"

# ====== LOAD MODEL ======
model = YOLO(MODEL_PATH)

# ====== LOAD OCR ======
reader = easyocr.Reader(['en'], gpu=False)


# ====== PREPROCESS ẢNH BIỂN SỐ ======
def preprocess_plate(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    return thresh


# ====== OCR ======
def read_plate_easyocr(img):
    results = reader.readtext(img)

    best_text = ""
    best_score = 0

    for (bbox, t, prob) in results:
        if prob > best_score:
            best_text = t
            best_score = prob

    text = re.sub(r'[^A-Z0-9]', '', best_text.upper())

    # sửa lỗi phổ biến
    text = text.replace("O", "0")
    text = text.replace("I", "1")
    text = text.replace("Z", "2")
    text = text.replace("S", "5")

    return text


# ====== FORMAT BIỂN SỐ VN ======
def format_plate(text):
    if len(text) == 8:
        return text[:2] + "-" + text[2:4] + "." + text[4:]
    elif len(text) == 9:
        return text[:2] + "-" + text[2:5] + "." + text[5:]
    return text


# ====== MAIN ======
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Không mở được video")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔥 resize frame để detect tốt hơn
    frame = cv2.resize(frame, None, fx=1.5, fy=1.5)

    # 🔥 giảm conf để dễ detect
    results = model(frame, conf=0.15)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        plate = frame[y1:y2, x1:x2]

        if plate.size == 0:
            continue

        # 🔥 lọc box sai bằng tỉ lệ
        h, w = plate.shape[:2]
        if h == 0 or w == 0:
            continue

        ratio = w / h
        if ratio < 2 or ratio > 6:
            continue

        # 🔥 resize mạnh hơn cho OCR
        plate = cv2.resize(plate, None, fx=3, fy=3)

        # 🔥 preprocess trước OCR
        processed = preprocess_plate(plate)

        # OCR
        text = read_plate_easyocr(processed)

        if text == "":
            continue

        text = format_plate(text)

        # vẽ box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # hiển thị text
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 255, 0), 2)

        # debug
        cv2.imshow("Plate", processed)

    cv2.imshow("ALPR EasyOCR", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()