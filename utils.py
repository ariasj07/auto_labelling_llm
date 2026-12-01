import base64
import shutil
from pathlib import Path
import json
from datetime import datetime
from textwrap import dedent

import cv2

from config import(
    BASE_DIR,
    IMAGE_EXTENSIONS,
    TO_PROCESS_FOLDER,
    LOGS_DIR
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


def move_to_processed(image_path: Path, processed_dir: Path):
    processed_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(image_path, processed_dir.joinpath(image_path.name))


def write_labels(labels: list[dict], file_name: str, dimentions: tuple[int, int], input_tokens: int, output_tokens: int, labels_dir: Path):
    labels_dir.mkdir(parents=True, exist_ok=True)
    print(labels)
    with open(labels_dir.joinpath(f"{Path(file_name).stem}.json"), "w", encoding="utf-8") as file:
        json.dump(
            {
                "file_name": file_name,
                "detections": labels,
                "dimention_width": dimentions[0],
                "dimention_height": dimentions[1],
                "token_usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
            },
            file,
            indent=4,
        )

def generate_log(input_tokens: int, output_tokens: int, output_pricing: float, input_pricing: float, pricing_unit: int, batch_name: str, init_time: float, end_time: float):
    input_cost = input_tokens * input_pricing / pricing_unit
    output_cost = output_tokens * output_pricing / pricing_unit
    total_cost = input_cost + output_cost
    LOGS_DIR.mkdir(exist_ok=True)
    start = datetime.fromtimestamp(init_time).strftime("%Y-%m-%d %H:%M:%S")
    end = datetime.fromtimestamp(end_time).strftime("%Y-%m-%d %H:%M:%S")
    with open(LOGS_DIR.joinpath(f"{batch_name}.md"), "w", encoding="utf-8") as file:
        file.write(dedent(f"""\
            # Batch Information
            Batch name: {batch_name}
            Start time: {start}
            End time: {end}
            Duration: {end_time - init_time:.2f} s

            # Token Usage
            Input tokens: {input_tokens}
            Output tokens: {output_tokens}

            # Pricing
            Output pricing: ${output_pricing} per {pricing_unit:,} tokens
            Input pricing: ${input_pricing} per {pricing_unit:,} tokens

            # Total cost
            Input cost: ${input_cost:.6f}
            Output cost: ${output_cost:.6f}
            Total cost: ${total_cost:.6f}
            """))