# +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
# Oscar Flores NC = 1389
# PRACTICA 8 - PREPROCESAMIENTO DE IMAGENES
# +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
import cv2
import numpy as np
import os
import math

carpeta = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ruta_imagen = os.path.join(carpeta, "resulados-1389", "imagen.jpg")
ruta_resultados = os.path.join(carpeta, "resulados-1389")

img = cv2.imread(ruta_imagen, cv2.IMREAD_COLOR)

if img is None:
    print("Error: No se pudo cargar la imagen.")
    exit()

print("Oscar Flores NC = 1389")
print("Imagen cargada correctamente")

# 1. IMAGEN ORIGINAL
cv2.imshow("Imagen original 1389", img)
cv2.imwrite(os.path.join(ruta_resultados, "original.jpg"), img)

# 2. SEPARACION DE CANALES BGR A COLOR
azul = np.zeros_like(img)
verde = np.zeros_like(img)
rojo = np.zeros_like(img)
azul[:, :, 0] = img[:, :, 0]
verde[:, :, 1] = img[:, :, 1]
rojo[:, :, 2] = img[:, :, 2]
cv2.imshow("Canal azul 1389", azul)
cv2.imshow("Canal verde 1389", verde)
cv2.imshow("Canal rojo 1389", rojo)
cv2.imwrite(os.path.join(ruta_resultados, "azul.jpg"), azul)
cv2.imwrite(os.path.join(ruta_resultados, "verde.jpg"), verde)
cv2.imwrite(os.path.join(ruta_resultados, "rojo.jpg"), rojo)

# 3. ESCALA DE GRISES
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("Escala de grises 1389", gray)
cv2.imwrite(os.path.join(ruta_resultados, "grises.jpg"), gray)

# 4. DETECCION DE ROSTROS Y OJOS
if not hasattr(cv2, "CascadeClassifier"):
    print("Error: CascadeClassifier no esta disponible en esta version de OpenCV.")
    exit()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

if face_cascade.empty() or eyes_cascade.empty():
    print("Error: No se pudieron cargar los clasificadores Haar.")
    exit()

faces_detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
imagen_rostros = img.copy()

if len(faces_detected) > 0:
    print("Rostros detectados:", len(faces_detected))
    x, y, w, h = max(faces_detected, key=lambda face: face[2] * face[3])
    cv2.rectangle(imagen_rostros, (x, y), (x + w, y + h), (0, 255, 0), 2)
    rostro_gray = gray[y:y+h, x:x+w]
    eyes = eyes_cascade.detectMultiScale(rostro_gray, scaleFactor=1.1, minNeighbors=5)

    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(imagen_rostros, (x + ex, y + ey), (x + ex + ew, y + ey + eh), (255, 255, 255), 2)

    print("Ojos detectados:", len(eyes))
    cv2.imshow("Deteccion de rostros y ojos 1389", imagen_rostros)
    cv2.imwrite(os.path.join(ruta_resultados, "rostros_ojos.jpg"), imagen_rostros)

    # 5. ROTACION DE IMAGEN
    if len(eyes) >= 2:
        ojos_ordenados = sorted(eyes, key=lambda ojo: ojo[0])
        ojo1 = ojos_ordenados[0]
        ojo2 = ojos_ordenados[1]
        centro1 = (x + ojo1[0] + ojo1[2] / 2, y + ojo1[1] + ojo1[3] / 2)
        centro2 = (x + ojo2[0] + ojo2[2] / 2, y + ojo2[1] + ojo2[3] / 2)
        dx = centro2[0] - centro1[0]
        dy = centro2[1] - centro1[1]
        angulo = math.degrees(math.atan2(dy, dx))
        alto, ancho = img.shape[:2]
        M = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1)
        img_rotated = cv2.warpAffine(img, M, (ancho, alto))
        cv2.imshow("Imagen rotada 1389", img_rotated)
        cv2.imwrite(os.path.join(ruta_resultados, "rotada.jpg"), img_rotated)

        # 6. RECORTE DEL ROSTRO
        gray_rotated = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
        faces_rotated = face_cascade.detectMultiScale(gray_rotated, scaleFactor=1.1, minNeighbors=5)

        if len(faces_rotated) > 0:
            x, y, w, h = max(faces_rotated, key=lambda face: face[2] * face[3])
            padding = 20
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(ancho, x + w + padding)
            y2 = min(alto, y + h + padding)
            face_crop = img_rotated[y1:y2, x1:x2]
            cv2.imshow("Recorte facial 1389", face_crop)
            cv2.imwrite(os.path.join(ruta_resultados, "recorte.jpg"), face_crop)

            # 7. REDIMENSIONAMIENTO
            resized = cv2.resize(face_crop, (224, 224), interpolation=cv2.INTER_AREA)
            cv2.imshow("Imagen redimensionada 1389", resized)
            cv2.imwrite(os.path.join(ruta_resultados, "redimensionada.jpg"), resized)

            # 8. NORMALIZACION
            normalized = cv2.normalize(resized, None, 0, 255, cv2.NORM_MINMAX)
            cv2.imshow("Imagen normalizada 1389", normalized)
            cv2.imwrite(os.path.join(ruta_resultados, "normalizada.jpg"), normalized)
        else:
            print("No se detecto el rostro despues de rotar.")
    else:
        print("No se detectaron suficientes ojos para rotar.")
else:
    print("No se detectaron rostros en la imagen.")

print("Preprocesamiento terminado.")
print("Resultados guardados en:", ruta_resultados)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Oscar Flores NC = 1389")