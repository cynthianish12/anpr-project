import cv2
from detect import detect_plate
from align import align_plate
from ocr import read_text
from validate import is_valid_plate
from temporal import confirm_plate

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    plate = detect_plate(frame)

    if plate is not None:
        aligned = align_plate(plate)
        text = read_text(aligned)

        if is_valid_plate(text):
            confirmed = confirm_plate(text)

            if confirmed:
                print("FINAL PLATE:", confirmed)

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()