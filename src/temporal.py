from collections import Counter

history = []

def confirm_plate(text):
    history.append(text)

    if len(history) > 5:
        history.pop(0)

    most_common = Counter(history).most_common(1)

    if most_common and most_common[0][1] >= 3:
        return most_common[0][0]

    return None