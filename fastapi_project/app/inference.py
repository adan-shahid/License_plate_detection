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
    