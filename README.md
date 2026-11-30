![Etiquetado automático con LLMs](header/header.png)

# Etiquetado automático con LLMs
Este proyecto permite etiquetar batches de imagenes con LLM por medio de API

## Estructura del proyecto
Al clonar este proyecto se debe crear la siguiente estructura:
- `config.toml`
En este archivo se debe definir las clases a buscar para el etiquetado, ejemplo:
```toml
classes = [
    "Box",
]
```
- `to_label/`
En este directorio se deben subir las imagenes que se buscan etiquetar
# Ejecutar el etiquetado
Para etiquetar un primer lote de ímagenes primero se debe definir el modelo a usar. Este proyecto por defecto usa la librería de OpenAI.
En las variables de entorno se debe colocar:
- `MODEL_NAME`: Nombre del modelo a usar (id). Ejemplo: `gpt-6-luna`
- `LLM_API_KEY`: API Key del servicio

Con eso una vez definido, se puede emplear el script con:
```python
python script.py [LIMITE DE IMAGENES A TRABAJAR]
```
Ejemplo:
```python
python script.py 10
```
Así el script trabajará sobre 10 imagenes del directorio `to_label/`
**Importante**: El proyecto tomará cada imagen que trabaja, guarda sus labels, y mueve dicha imagen a `processed/` con el mismo nombre. Así si el modelo falla en una respuesta, se agotan los créditos de API, algun rate limit, o cualquier otro fallo, la misma imagen no se procesa dos veces y sus labels quedan guardados en `labels/` con el nombre `nombre_original_de_la_imagen.json`

En dichos archivos de labels en `labels/` llevarán la siguiente estructura, por ejemplo:

```json
{
    "file_name": "IMG_8309 (1).JPG",
    "detections": [
        {
            "class": "Box",
            "coords": {
                "x1": 525,
                "y1": 1085,
                "x2": 1250,
                "y2": 2190
            }
        },
        {
            "class": "Box",
            "coords": {
                "x1": 1715,
                "y1": 1550,
                "x2": 2360,
                "y2": 2400
            }
        }
    ]
}
```

Lo que indica que en `processed/IMG_8309 (1).JPG`, (anteriormente en `to_label/IMG_8309 (1).JPG`) se encontraron dos objetos de clases Box

# Comprobar el etiquetado
Se encuentra el script `draw_boxes.py`, el cual se podrá ejecutar en CLI:

```pwsh
python draw_boxes.py <file_name> [-t THICKNESS] [--show]
```

Parámetros:
- `file_name` (obligatorio): Nombre del archivo de imagen dentro de `processed/` (también acepta una ruta, ya que extrae el nombre del archivo automáticamente).
- `-t`, `--thickness` (opcional): Grosor de las líneas de los recuadros en píxeles. Por defecto es `2`.
- `--show` (opcional): Abre una ventana mostrando la imagen resultante (presiona cualquier tecla para cerrarla).

Ejemplos:
```pwsh
# Solo guarda la imagen anotada
python draw_boxes.py "IMG_8309 (1).JPG"

# Guarda y muestra la imagen con un grosor de línea de 4px
python draw_boxes.py "processed/IMG_8309 (1).JPG" -t 4 --show
```

El resultado se guardará en `processed/` con el sufijo `_annotated.jpg` (por ejemplo, `processed/IMG_8309 (1)_annotated.jpg`).

## Requisitos
- Python 3.11+ (por `tomllib`)
- Dependencias: `openai`, `pydantic`, `python-dotenv`, `opencv-python`

```pwsh
pip -r install requirements.txt
```
