import re

def is_valid_plate(text):
    pattern = r'^[A-Z0-9]{5,10}$'
    return re.match(pattern, text) is not None