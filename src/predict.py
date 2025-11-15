import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.inception_v3 import preprocess_input # Importante para InceptionV3
import tensorflow as tf

# --- Configuración ---
IMG_SIZE = (150, 150) # Debe coincidir con el tamaño usado en el entrenamiento

# --- Cargar Modelo ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----- ¡APUNTAR AL MODELO ENTRENADO CON EL DATASET COMPLETO Y PREPROCESSING CORRECTO! -----
MODEL_FILENAME = 'modelo_caballo_inception_full_PREPROCESSED.h5' 
# ---------------------------------------------------------------------------------------

MODEL_PATH = os.path.join(BASE_DIR, '..', 'model', MODEL_FILENAME)

tf.get_logger().setLevel('ERROR') # Suprimir logs innecesarios de TensorFlow

if not os.path.exists(MODEL_PATH):
    print(f"Error Crítico: El archivo del modelo '{MODEL_FILENAME}' no se encontró en: {MODEL_PATH}")
    print(f"Asegúrate de que el modelo '{MODEL_FILENAME}' exista en la carpeta 'model/' relativa a 'src/'.")
    exit()
try:
    model = load_model(MODEL_PATH, compile=False) # compile=False es usual para inferencia
    print(f"Modelo cargado desde: {MODEL_PATH}")
except Exception as e:
    print(f"Error Crítico al cargar el modelo desde '{MODEL_PATH}': {e}")
    exit()

# Definición de clases para el dataset completo.
# Basado en la salida de tu script de entrenamiento del dataset completo:
# Clases encontradas (entrenamiento): ['caballos', 'no_caballo'] (o como se llamen tus carpetas)
# Asegúrate de que el orden sea: [clase_etiqueta_0, clase_etiqueta_1]
CLASSES = ['caballos', 'no_caballo'] # Si tu segunda carpeta se llama 'otra_clase', cámbialo aquí.

def predict_image(image_path):
    """
    Carga una imagen, la preprocesa usando preprocess_input de InceptionV3, 
    y devuelve la predicción del modelo.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Archivo de imagen no encontrado en la ruta: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen en: {image_path}. Verifica el archivo.")
    
    img_resized = cv2.resize(img, IMG_SIZE)
    
    # Preprocesamiento específico para InceptionV3
    # cv2.imread carga en BGR. preprocess_input maneja la conversión a RGB si es necesario
    # y reescala los píxeles al rango [-1, 1] que InceptionV3 espera.
    img_to_preprocess = img_resized.astype('float32') 
    img_expanded = np.expand_dims(img_to_preprocess, axis=0) # Crear un batch de 1 imagen
    img_preprocessed = preprocess_input(img_expanded) # Aplicar el preprocesamiento de InceptionV3
    
    # Predicción
    prediction_output = model.predict(img_preprocessed, verbose=0) # verbose=0 para silenciar la barra de progreso
    prediction_value = prediction_output[0][0] # Salida sigmoide (un valor entre 0 y 1)

    # ----- LÍNEAS DE DEPURACIÓN -----
    print(f"DEBUG: Ruta de imagen: {image_path}")
    print(f"DEBUG: Valor crudo de predicción (sigmoid output): {prediction_value:.4f}")
    # ----- FIN LÍNEAS DE DEPURACIÓN -----

    # Interpretación de la predicción
    # Si prediction_value < 0.5, es la clase en el índice 0 (ej. 'caballos')
    # Si prediction_value >= 0.5, es la clase en el índice 1 (ej. 'no_caballo')
    class_index = 1 if prediction_value >= 0.5 else 0
    
    predicted_class_name = "Error: Índice de clase fuera de rango" # Valor por defecto
    if class_index < len(CLASSES):
        predicted_class_name = CLASSES[class_index]
        
    print(f"DEBUG: Índice de clase determinado: {class_index}, Nombre de clase: {predicted_class_name}")

    return predicted_class_name
