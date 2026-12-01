from pathlib import Path

BASE_DIR = Path(__file__).parent
PROCESSED_DIR = BASE_DIR.joinpath("processed")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
TO_PROCESS_FOLDER = "to_label"
LABELS_DIR = Path(__file__).parent.joinpath("labels")
LOGS_DIR = Path(__file__).parent.joinpath("logs")