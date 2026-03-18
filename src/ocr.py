import pytesseract

def read_text(image):
    text = pytesseract.image_to_string(image, config='--psm 8')
    return text.strip()