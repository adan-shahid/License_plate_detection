from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR /"ml" / "license_plate_model.pth"

MEDIA_ROOT = BASE_DIR/ "media"
UPLOAD_DIR = MEDIA_ROOT / "uploads"
RESULTS_DIR = MEDIA_ROOT / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CONF_THRESHOLD = 0.6

