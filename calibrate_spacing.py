"""Build the optional private spacing profile from annotated word crops."""
import json
from pathlib import Path

import cv2
import numpy as np


def extract(image, boxes):
    gray = image[:, :, 2]
    diff = cv2.subtract(cv2.GaussianBlur(gray, (0, 0), 9), gray)
    ink = np.clip((diff.astype(float) - 21) * 2.8, 0, 255).astype("uint8")
    refs = {}
    for word, (left, top, right, bottom) in boxes.items():
        if not (word.isascii() and word.isalpha() and len(word) > 1):
            raise ValueError(f"Expected a word of at least two English letters: {word}")
        if not (0 <= left < right <= gray.shape[1] and 0 <= top < bottom <= gray.shape[0]):
            raise ValueError(f"Invalid bounds for {word}")
        crop = ink[top:bottom, left:right].copy()
        count, ids, stats, _ = cv2.connectedComponentsWithStats((crop > 90).astype("uint8"))
        for i in range(1, count):
            if stats[i, 4] < 15 or stats[i, 3] < 3:
                crop[ids == i] = 0
        y, x = np.where(crop > 90)
        if not x.size:
            raise ValueError(f"No ink found for {word}")
        refs[word] = crop[y.min():y.max()+1, x.min():x.max()+1]
    if not refs:
        raise ValueError("Provide at least one word crop")
    return refs


if __name__ == "__main__":
    data = Path(__file__).parent / "data"
    image = cv2.imread(str(data / "letter_update.png"))
    if image is None:
        raise FileNotFoundError(data / "letter_update.png")
    boxes = json.loads((data / "spacing_boxes.json").read_text(encoding="utf-8-sig"))
    refs = extract(image, boxes)
    np.savez_compressed(data / "spacing_refs.npz", **refs)
    print(f"Saved {len(refs)} word samples. Restart Inkbook to apply the profile.")
