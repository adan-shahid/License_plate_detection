import os
import cv2
import torch
from torchvision.transforms import functional as F
from .model_loader import load_model, load_reader
from .config import RESULTS_DIR, CONF_THRESHOLD

def process_image(image_path):
    #getting the trained model and ocr reader
    model = load_model()
    reader = load_reader()

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Could not read the image")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_tensor = F.to_tensor(img_rgb)

    #detecing licese plates
    with torch.no_grad():
        output = model([img_tensor])[0]

    license_plates = []

    #processing the detected license plates
    for box, score in zip(output["boxes"], output["scores"]):
        if score < CONF_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(int, box.tolist())

        plate = img[y1:y1, x1:x2]

        #reading license plate
        ocr_result = reader.readtext(plate)

        if ocr_result:
            text = " ".join(result[1] for result in ocr_result)
            license_plates.append(text)
        else:
            text = "unreadable"
            license_plates.append(text)

    return license_plates