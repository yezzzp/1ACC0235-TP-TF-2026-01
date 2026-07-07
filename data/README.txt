Dataset: SROIE v2 (Scanned Receipt OCR and Information Extraction) — ICDAR 2019
Descarga oficial: https://www.kaggle.com/datasets/urbikn/sroie-datasetv2

No se incluyen las 973 imágenes (~2 GB) por tamaño; el notebook las descarga
automáticamente con kagglehub al ejecutarse.

Archivos incluidos:
- etiquetas_modelo2.csv : etiquetas generadas por el pipeline clásico (Modelo 1)
  para las 3 preguntas de clasificación (pseudo-etiquetado), usadas para entrenar
  y evaluar el Modelo 2. Columnas: img_path, label_q1 (0=Óptimo/1=Rechazado),
  label_q2 (0=Intacto/1=Dañado), label_q3 (0=Tabular/1=Texto libre) + valores
  numéricos de los descriptores.
