import base64
import shutil
from pathlib import Path
import json

import cv2

from config import(
    BASE_DIR,
    PROCESSED_DIR,
    IMAGE_EXTENSIONS,
    TO_PROCESS_FOLDER,
    LABELS_DIR
)



# funcion para codificar la imagen
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


# Genera hasta limit imgs desde la carpeta con sus dimensiones y base64
def iter_images(limit: int):
    source = BASE_DIR.joinpath(TO_PROCESS_FOLDER)
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    for image_path in files[:limit]:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"No se pudo leer {image_path.name}, se omite")
            continue


        yield {
            "path": image_path,
            "dimensions": image.shape[:2],  # (height, width)
            "base64_image": encode_image(image_path),
        }


def move_to_processed(image_path: Path):
    PROCESSED_DIR.mkdir(exist_ok=True)
    shutil.move(image_path, PROCESSED_DIR.joinpath(image_path.name))


def write_labels(labels: list[dict], file_name: str):
    LABELS_DIR.mkdir(exist_ok=True)
    with open(LABELS_DIR.joinpath(f"{Path(file_name).stem}.json"), "w", encoding="utf-8") as file:
        json.dump({"file_name": file_name, "detections": labels}, file, indent=4)
