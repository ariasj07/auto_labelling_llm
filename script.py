import os
import tomllib
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
import sys

from utils import iter_images, move_to_processed, write_labels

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
    return response.output_parsed


def label_image(image: dict):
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
        for detection in response.detections
    ]

    write_labels(labels, file_name=file_name)
    move_to_processed(image["path"])
    print(f"{file_name}: {len(labels)} labels")

def main(limit: int):
    for image in iter_images(limit=limit):
        label_image(image)

if __name__ == "__main__":
    main(limit=int(sys.argv[1]))