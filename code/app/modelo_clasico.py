import cv2
import numpy as np

UMBRAL_Q1_VARIANZA = 1500
UMBRAL_Q2_LAPLACIANO = 3500
UMBRAL_Q3_ALINEACION = 25


def ordenar_puntos(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def procesar_recibo_clasico(ruta_imagen):
    """Pipeline completo del Modelo 1. Retorna diagnóstico con las 3 respuestas."""
    img_bgr = cv2.imread(ruta_imagen)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(gray)

    img_blur = cv2.GaussianBlur(img_clahe, (5, 5), 0)
    bordes = cv2.Canny(img_blur, 50, 150)

    contornos, _ = cv2.findContours(bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contornos = sorted(contornos, key=cv2.contourArea, reverse=True)

    recibo_contorno = None
    area_total = img_rgb.shape[0] * img_rgb.shape[1]
    for c in contornos:
        area = cv2.contourArea(c)
        if area > 0.2 * area_total:
            perimetro = cv2.arcLength(c, True)
            aprox = cv2.approxPolyDP(c, 0.02 * perimetro, True)
            if len(aprox) == 4:
                recibo_contorno = aprox
                break

    if recibo_contorno is not None:
        rect = ordenar_puntos(recibo_contorno.reshape(4, 2))
        (tl, tr, br, bl) = rect
        widthA = np.linalg.norm(br - bl)
        widthB = np.linalg.norm(tr - tl)
        maxWidth = max(int(widthA), int(widthB))
        heightA = np.linalg.norm(tr - br)
        heightB = np.linalg.norm(tl - bl)
        maxHeight = max(int(heightA), int(heightB))
        dst = np.array([[0, 0], [maxWidth-1, 0], [maxWidth-1, maxHeight-1], [0, maxHeight-1]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        warped_clahe = cv2.warpPerspective(img_clahe, M, (maxWidth, maxHeight))
    else:
        warped_clahe = img_clahe.copy()

    thresh = cv2.adaptiveThreshold(warped_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 21, 10)
    kernel_rect = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    cierre = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_rect)
    bloques_texto = cv2.dilate(cierre, kernel_rect, iterations=1)
    contornos_texto, _ = cv2.findContours(bloques_texto, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    varianza = np.var(warped_clahe)
    lap_var = cv2.Laplacian(warped_clahe, cv2.CV_64F).var()

    cajas = [cv2.boundingRect(c) for c in contornos_texto if cv2.contourArea(c) > 100]
    lineas_multiples = 0
    for idx in range(len(cajas)):
        cy = cajas[idx][1] + cajas[idx][3] / 2
        inter = sum(1 for j in range(len(cajas)) if idx != j and cajas[j][1] < cy < cajas[j][1]+cajas[j][3])
        if inter > 0:
            lineas_multiples += 1
    alineacion = (lineas_multiples / len(cajas)) * 100 if cajas else 0

    return {
        'q1': {'clase': 'Óptimo' if varianza > UMBRAL_Q1_VARIANZA else 'Rechazado', 'valor': round(varianza, 1)},
        'q2': {'clase': 'Dañado' if lap_var >= UMBRAL_Q2_LAPLACIANO else 'Intacto', 'valor': round(lap_var, 1)},
        'q3': {'clase': 'Texto Libre' if alineacion <= UMBRAL_Q3_ALINEACION else 'Tabular', 'valor': round(alineacion, 1)},
    }