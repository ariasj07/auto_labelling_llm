![Etiquetado automático con LLMs](header/header.png)

# Etiquetado automático con LLMs

Manda imágenes de `to_label/` a un modelo de visión (API de OpenAI) y guarda un JSON de bounding boxes por imagen.

## Setup

Python 3.11+.

```
pip install -r requirements.txt
```

`.env`:

```
LLM_API_KEY=
MODEL_NAME=
```

`config.toml` lista las clases a buscar. No se versiona.

```toml
classes = [
    "Car_Plate",
]
```

Formatos: `.jpg`, `.jpeg`, `.png`.

## Etiquetar

```
python script.py LIMITE
```

Con nombre de lote y costo (los precios son por `--pricing_unit` tokens, por defecto 1 000 000):

```
python script.py 10 --batch primer-lote --input_pricing 0.1 --output_pricing 0.5
```

`--batch` exige `--input_pricing` y `--output_pricing`. Escribe `logs/<batch>.md` y guarda en `processed/<batch>/` y `labels/<batch>/`. Sin `--batch`, imágenes y labels van directo a `processed/` y `labels/`.

Si la API responde, la imagen sale de `to_label/`. Si falla antes de escribir el JSON, se queda ahí.

## Labels

Un JSON por imagen, mismo stem:

```json
{
    "file_name": "IMG_0458.JPG",
    "detections": [
        {
            "class": "Car_Plate",
            "coords": { "x1": 525, "y1": 1085, "x2": 1250, "y2": 2190 }
        }
    ],
    "dimention_width": 3024,
    "dimention_height": 4032,
    "token_usage": {
        "input_tokens": 3200,
        "output_tokens": 180
    }
}
```

`coords` está en píxeles de la imagen original.

## Revisar

La ruta tiene que colgar de `processed/`. El script usa esa carpeta para ubicar el JSON del lote.

```
python draw_boxes.py processed/primer-lote/IMG_0458.JPG
python draw_boxes.py processed/primer-lote/IMG_0458.JPG -t 4 --show
```

Deja `<stem>_annotated.jpg` junto a la imagen. `--show` abre una ventana; cualquier tecla la cierra. `-t` es el grosor del rectángulo, por defecto 2.
