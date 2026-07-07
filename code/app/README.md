# App de demostración — Evaluación de calidad de recibos

Interfaz web (Flask) que ejecuta los dos modelos del proyecto sobre una imagen
de recibo subida por el usuario y muestra sus respuestas lado a lado con el
tiempo de inferencia:

- **Modelo 1**: pipeline clásico de procesamiento de imágenes (OpenCV).
- **Modelo 2**: EfficientNetV2-S multi-tarea (checkpoint `receipt_classifier_cnn.pth`).

## Ejecución

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Abrir <http://localhost:5000> y subir una imagen de recibo (p. ej. del dataset SROIE v2).
No requiere GPU.
