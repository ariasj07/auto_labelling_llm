import os
import time
import tomllib
from pathlib import Path
from typing import List
import argparse

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
import sys

from config import LABELS_DIR, PROCESSED_DIR
from utils import iter_images, move_to_processed, write_labels, generate_log

load_dotenv()

with open(Path(__file__).parent.joinpath("config.toml"), "rb") as f:
    CLASSES = tomllib.load(f)["classes"]


class Coordinates(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class Detection(BaseModel):
    class_name: str = Field(description="The name of the object that was detected")
    coords: Coordinates


class ExpectedResponse(BaseModel):
    detections: List[Detection]


client = OpenAI(
    api_key=os.getenv("LLM_API_KEY")
)


def get_response(base64_image: str, width: int, height: int):
    response = client.responses.parse(
        model=os.getenv("MODEL_NAME"),
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"Give the coordinates of a rectangle for every object found in the image, of {width}x{height} pixels (width x height). Look for the objects: {', '.join(CLASSES)}"
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{base64_image}"
                    }
                ]
            }
        ],
        text_format=ExpectedResponse,
    )
    return {
        "response": response.output_parsed,
        "tokens_input": response.usage.input_tokens,
        "tokens_output": response.usage.output_tokens,
    }


def label_image(image: dict, labels_dir: Path, processed_dir: Path):
    file_name = image["path"].name
    height, width = image["dimensions"]

    response = get_response(
        base64_image=image["base64_image"],
        width=width,
        height=height,
    )

    labels = [
        {
            "class": detection.class_name,
            "coords": detection.coords.model_dump(),
        }
        for detection in response["response"].detections
    ]

    write_labels(
        labels=labels,
        file_name=file_name,
        dimentions=(width, height),
        input_tokens=response["tokens_input"],
        output_tokens=response["tokens_output"],
        labels_dir=labels_dir,
    )
    
    move_to_processed(image["path"], processed_dir=processed_dir)
    print(f"{file_name}: {len(labels)} labels")

    return (response["tokens_input"], response["tokens_output"])

def main(limit: int, batch_name: str | None) -> dict:
    labels_dir = LABELS_DIR if batch_name is None else LABELS_DIR.joinpath(batch_name)
    processed_dir = PROCESSED_DIR if batch_name is None else PROCESSED_DIR.joinpath(batch_name)

    input_tokens = 0
    output_tokens = 0
    init_time = time.time()

    for image in iter_images(limit=limit):
        image_input_tokens, image_output_tokens = label_image(
            image,
            labels_dir=labels_dir,
            processed_dir=processed_dir,
        )
        input_tokens += image_input_tokens
        output_tokens += image_output_tokens

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "init_time": init_time,
        "end_time": time.time(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Etiqueta imágenes con LLM."
    )
    
    parser.add_argument(
        "limit",
        help="Cantidad de imágenes a procesar",
        default=10,
        type=int,
    )


    parser.add_argument(
        "--batch",
        help="Generar un log de las imágenes procesadas",
    )

    parser.add_argument(
        "--output_pricing",
        help="Precio por token de salida",
        type=float,
    )

    parser.add_argument(
        "--input_pricing",
        help="Precio por token de entrada",
        type=float,
    )

    parser.add_argument(
        "--pricing_unit",
        help="Cantidad de tokens a la que corresponden --input_pricing y --output_pricing",
        type=int,
        default=1_000_000,
    )

    args = parser.parse_args()

    if args.batch is not None and (args.output_pricing is None or args.input_pricing is None):
        parser.error("--batch requiere --output_pricing y --input_pricing")

    return args

if __name__ == "__main__":
    args = parse_args()
    stats = main(limit=args.limit, batch_name=args.batch)

    if args.batch is not None:
        generate_log(
            **stats,
            input_pricing=args.input_pricing,
            output_pricing=args.output_pricing,
            pricing_unit=args.pricing_unit,
            batch_name=args.batch,
        )
