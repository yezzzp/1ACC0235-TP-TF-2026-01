# Evaluación automática de calidad de recibos escaneados

**Curso:** 1ACC0235 – Procesamiento de Imágenes (UPC, 2026-01, NRC 3237)
**Trabajo Parcial / Final**

## Objetivo del trabajo

Desarrollar y contrastar dos enfoques de visión computacional que evalúan la calidad de
imágenes de recibos escaneados **antes** de su procesamiento OCR, respondiendo tres
preguntas de clasificación: calidad óptica (Óptimo/Rechazado), estado físico
(Intacto/Dañado) y estructura del layout (Tabular/Texto libre).

- **Modelo 1:** pipeline clásico de procesamiento de imágenes (CLAHE, Canny, Transformada
  de Hough, corrección de perspectiva, umbralización adaptativa, morfología matemática y
  clasificación por reglas sobre descriptores).
- **Modelo 2:** red profunda multi-tarea EfficientNetV2-S con transfer learning
  (ImageNet), entrenada por destilación sobre las etiquetas del Modelo 1 y exportada a
  ONNX.

## Integrantes

| Código | Alumno |
|---|---|
| U202312907 | Williams Claros |
| U202224404 | Sebastián Luna |
| U20231E612 | Jersson Aguilar |

## Dataset

**SROIE v2** (Scanned Receipt OCR and Information Extraction, ICDAR 2019): 973 imágenes
de recibos escaneados (626 de entrenamiento / 347 de prueba) con ruido de digitalización,
degradación térmica de tinta y dobleces estructurales. Incluye anotaciones oficiales de
cajas de texto y entidades semánticas, usadas como *ground truth* para las métricas de
segmentación (IoU) y OCR.

Descarga: <https://www.kaggle.com/datasets/urbikn/sroie-datasetv2> (el notebook la
realiza automáticamente vía `kagglehub`). En `data/` se incluyen las etiquetas generadas
para el entrenamiento del Modelo 2.

## Estructura del repositorio

```
├── code/   → notebook del proyecto (limpio y ejecutado) + modelo ONNX exportado
├── data/   → etiquetas generadas (etiquetas_modelo2.csv) e instrucciones de descarga
├── LICENSE
└── README.md
```

## Resultados y conclusiones

Contra las anotaciones oficiales del dataset, el pipeline clásico alcanzó una exactitud
OCR del **67.5 %** en la extracción del monto total, aunque su segmentación morfológica
mostró sobre-detección (F1 = 0.23), resultado que se reporta con transparencia. La red
profunda demostró que los criterios heurísticos del pipeline son aprendibles directamente
de los píxeles, con concordancias del **88.1 %** (calidad óptica), **92.1 %** (estado
físico) y **82.5 %** (layout). Como trabajo futuro se propone un etiquetado manual
independiente para estimar la exactitud absoluta de ambos modelos, la calibración
sistemática de los umbrales clásicos y el uso de un detector de texto entrenado para la
segmentación.

## Licencia

Este proyecto se distribuye bajo la licencia [MIT](LICENSE).
