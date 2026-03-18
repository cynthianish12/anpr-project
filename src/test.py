import cv2
import pytesseract
import re
from collections import Counter
import os
import glob
import numpy as np

# -----------------------
# Detection
# -----------------------
def detect_plate(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(blur, 30, 200)

    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    plate = None
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            if 2 <= aspect_ratio <= 6:
                plate = image[y:y+h, x:x+w]
                break
    return plate

# -----------------------
# Alignment / preprocessing
# -----------------------
def align_plate(plate):
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
    resized = cv2.resize(thresh, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return resized

# -----------------------
# OCR
# -----------------------
def read_text(image):
    text = pytesseract.image_to_string(
        image,
        config='--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    )
    return text.strip().replace(" ", "")

# -----------------------
# Validation
# -----------------------
def is_valid_plate(text):
    pattern = r'^[A-Z0-9]{5,10}$'
    return re.match(pattern, text) is not None

# -----------------------
# Temporal confirmation
# -----------------------
history = []
def confirm_plate(text):
    history.append(text)
    if len(history) > 5:
        history.pop(0)
    most_common = Counter(history).most_common(1)
    if most_common and most_common[0][1] >= 3:
        return most_common[0][0]
    return None

# -----------------------
# CSV setup
# -----------------------
csv_path = "../data/plates.csv"
if not os.path.exists(csv_path):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        f.write("image,plate\n")  # header

# -----------------------
# Main loop: process all images
# -----------------------
image_files = glob.glob("../screenshots/*.jpg") + glob.glob("../screenshots/*.png")

for img_file in image_files:
    print(f"\nProcessing: {img_file.split('/')[-1]}")
    image = cv2.imread(img_file)
    if image is None:
        print("ERROR: Image not found!")
        continue

    plate = detect_plate(image)
    if plate is None:
        print("No plate detected!")
        cv2.imshow("Original", image)
        cv2.waitKey(500)  # show for 0.5 sec
        continue

    aligned = align_plate(plate)
    text = read_text(aligned)
    print("OCR TEXT:", text)

    if is_valid_plate(text):
        confirmed = confirm_plate(text)
        if confirmed:
            # Save to CSV
            with open(csv_path, "a", newline="") as f:
                f.write(f"{img_file.split('/')[-1]},{confirmed}\n")
            print("FINAL PLATE:", confirmed)
    else:
        print("Plate rejected (invalid)")

    # Show windows for screenshots
    cv2.imshow("Original Image", image)
    cv2.imshow("Detected Plate", plate)
    cv2.imshow("Aligned for OCR", aligned)
    cv2.waitKey(1000)  # show each image for 1 second

cv2.destroyAllWindows()
print("\nProcessing finished. Results saved to data/plates.csv")