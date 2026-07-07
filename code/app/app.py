import os
import time
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

from modelo_clasico import procesar_recibo_clasico
from modelo_cnn import procesar_recibo_cnn

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'imagen' not in request.files:
        return jsonify({'error': 'No se envió ninguna imagen'}), 400

    archivo = request.files['imagen']
    nombre = secure_filename(archivo.filename)
    ruta = os.path.join(app.config['UPLOAD_FOLDER'], nombre)
    archivo.save(ruta)

    # --- Modelo 1: Pipeline Clásico ---
    t0 = time.perf_counter()
    resultado_m1 = procesar_recibo_clasico(ruta)
    tiempo_m1 = (time.perf_counter() - t0) * 1000  # ms

    # --- Modelo 2: EfficientNetV2-S ---
    t0 = time.perf_counter()
    resultado_m2 = procesar_recibo_cnn(ruta)
    tiempo_m2 = (time.perf_counter() - t0) * 1000  # ms

    return jsonify({
        'imagen_url': f'/uploads/{nombre}',
        'modelo1': {**resultado_m1, 'tiempo_ms': round(tiempo_m1, 1)},
        'modelo2': {**resultado_m2, 'tiempo_ms': round(tiempo_m2, 1)},
    })


@app.route('/uploads/<nombre>')
def uploaded_file(nombre):
    from flask import send_from_directory
    return send_from_directory(app.config['UPLOAD_FOLDER'], nombre)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)