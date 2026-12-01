import json
from pathlib import Path
import sys
import argparse


import cv2

from config import(
    BASE_DIR,
    PROCESSED_DIR,
    IMAGE_EXTENSIONS,
    TO_PROCESS_FOLDER,
    LABELS_DIR
)

def draw_boxes(image_path: Path, thickness: int = 2, show: bool = False):
    file_name = image_path.name
    batch_dir = image_path.resolve().parent.relative_to(PROCESSED_DIR)
    image = cv2.imread(str(image_path))
    labels = json.load(open(LABELS_DIR.joinpath(batch_dir, f"{image_path.stem}.json")))
    detections = labels["detections"]
    for d in detections:
        class_name = d["class"]
        coords = d["coords"]
        x1 = coords["x1"]
        y1 = coords["y1"]
        x2 = coords["x2"]
        y2 = coords["y2"]
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), thickness)

    cv2.putText(image, class_name, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    cv2.imwrite(str(image_path.parent.joinpath(f"{image_path.stem}_annotated.jpg")), image)
    if show:
        cv2.imshow(file_name, image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dibuja bounding boxes sobre una imagen procesada."
    )
    
    # Argumento posicional (obligatorio)
    parser.add_argument("file_name", help="Nombre del archivo de imagen")
    
    # Argumentos opcionales
    parser.add_argument(
        "-t", "--thickness",
        type=int,
        default=2,
        help="Grosor de la línea del rectángulo (default: 2)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Mostrar la imagen al terminar",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    draw_boxes(
        image_path=Path(args.file_name),
        thickness=args.thickness,
        show=args.show,
    )

if __name__ == "__main__":
    main()