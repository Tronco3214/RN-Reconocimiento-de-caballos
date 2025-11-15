import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.inception_v3 import preprocess_input # Importante para InceptionV3
import tensorflow as tf 

# --- Configuración ---
IMG_WIDTH, IMG_HEIGHT = 150, 150 # Debe coincidir con el tamaño usado en el entrenamiento

# --- Cargar el Modelo Entrenado ---
# Construir la ruta al modelo. Asume que este script está en 'src/' y el modelo en 'model/'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----- ¡ASEGÚRATE DE QUE ESTA LÍNEA APUNTE AL MODELO CORRECTO Y MÁS RECIENTE! -----
MODEL_FILENAME = 'modelo_caballo_inception_full_PREPROCESSED.h5'
# -----------------------------------------------------------------------------------

MODEL_PATH = os.path.join(BASE_DIR, '..', 'model', MODEL_FILENAME)

# Suprimir mensajes de logging de TensorFlow/ABSL para una carga más limpia
tf.get_logger().setLevel('ERROR')

if not os.path.exists(MODEL_PATH):
    print(f"Error: El archivo del modelo no se encontró en la ruta: {MODEL_PATH}")
    print(f"Asegúrate de que el modelo '{MODEL_FILENAME}' exista en la carpeta 'model/'.")
    exit()

try:
    model = load_model(MODEL_PATH, compile=False)
    print(f"Modelo cargado exitosamente desde: {MODEL_PATH}")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    exit()

# Las clases deben coincidir con el orden que TensorFlow usó durante el entrenamiento del dataset completo.
# Si tus carpetas de datos eran 'caballos' y 'no_caballo' (o 'otra_clase'),
# y 'caballos' fue la primera alfabéticamente, entonces es la clase 0.
CLASSES = ['caballos', 'no_caballo'] # Ajusta 'no_caballo' si tu segunda carpeta se llama 'otra_clase'

def preprocess_frame_for_prediction(frame, target_width, target_height):
    """
    Preprocesa un fotograma de la cámara para que coincida con la entrada del modelo InceptionV3.
    """
    img_resized = cv2.resize(frame, (target_width, target_height))
    
    # Convertir a float32. preprocess_input espera datos en el rango [0, 255] o [-1, 1]
    # y los convierte al formato específico que InceptionV3 necesita (usualmente [-1, 1]).
    img_to_preprocess = img_resized.astype('float32')
    
    img_expanded = np.expand_dims(img_to_preprocess, axis=0)
    
    # Aplicar el preprocesamiento de InceptionV3
    img_preprocessed = preprocess_input(img_expanded)
    
    return img_preprocessed

def main_live_prediction():
    """
    Función principal para capturar video de la cámara y realizar predicciones en vivo.
    """
    cap = cv2.VideoCapture(0) # 0 para la cámara web predeterminada

    if not cap.isOpened():
        print("Error: No se pudo abrir la cámara.")
        return

    print("\nPresiona 'q' en la ventana de la cámara para salir.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: No se pudo leer el fotograma. Saliendo...")
            break

        # Preprocesar el fotograma para el modelo
        processed_frame_for_model = preprocess_frame_for_prediction(frame, IMG_WIDTH, IMG_HEIGHT)

        # Realizar la predicción
        prediction_value = model.predict(processed_frame_for_model, verbose=0)[0][0]

        # Determinar la clase
        predicted_class_index = 1 if prediction_value >= 0.5 else 0
        predicted_class_name = CLASSES[predicted_class_index]
        
        confidence = 0.0
        if predicted_class_index == 0: # Clase 'caballos'
            confidence = (1 - prediction_value) * 100
        else: # Clase 'no_caballo' (u 'otra_clase')
            confidence = prediction_value * 100

        prediction_text = f"Pred: {predicted_class_name} ({confidence:.1f}%)"
        
        # Mostrar la predicción en el fotograma
        # Cambiar el color del texto según la clase para mejor visualización (opcional)
        text_color = (0, 255, 0) # Verde por defecto
        if predicted_class_index == 0 and confidence > 60: # Caballo con buena confianza
            text_color = (0, 255, 0) # Verde
        elif predicted_class_index == 1 and confidence > 60: # No Caballo con buena confianza
            text_color = (0, 0, 255) # Rojo
        else: # Baja confianza o clase inesperada
            text_color = (0, 255, 255) # Amarillo

        cv2.putText(frame, prediction_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, text_color, 2)
        cv2.imshow('Prediccion en Vivo (Presiona Q para salir)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Saliendo de la aplicación...")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main_live_prediction()
