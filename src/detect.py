import cv2
import numpy as np

def detect_plate(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 11, 17, 17)  # smooth but keep edges
    edged = cv2.Canny(blur, 30, 200)  # detect edges

    # Find contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    plate = None
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:  # rectangle
            x, y, w, h = cv2.boundingRect(approx)
            # Optional: filter by aspect ratio
            aspect_ratio = w / float(h)
            if 2 <= aspect_ratio <= 6:  # typical plate shape
                plate = image[y:y+h, x:x+w]
                break

    return plate