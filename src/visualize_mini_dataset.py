import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

# Parámetros (deben coincidir con los de tu script de entrenamiento del mini-dataset)
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 4 # El mismo batch_size que usaste en train_model_mini_DEBUG.py

# Rutas
BASE_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# Asegúrate de que esta ruta sea correcta para tu mini_dataset
BASE_DATA_DIR = os.path.join(BASE_PROJECT_DIR, 'data', 'mini_dataset')
# O la ruta absoluta si es diferente:
# BASE_DATA_DIR = r"C:\Ruta\Completa\A\Tu\mini_dataset"

MODEL_DIR = os.path.join(BASE_PROJECT_DIR, 'model') # Donde se guardará la imagen de previsualización
PREVIEW_FILENAME = 'mini_dataset_sample_preview.png'

print(f"Directorio base del mini-dataset a visualizar: {BASE_DATA_DIR}")

if not os.path.exists(BASE_DATA_DIR) or not os.path.isdir(BASE_DATA_DIR):
    print(f"Error Crítico: El directorio del mini-dataset no se encontró en: {BASE_DATA_DIR}")
    print("Por favor, verifica la ruta y la ubicación de tu carpeta 'mini_dataset'.")
    exit()

# Cargar una pequeña porción del dataset para visualización
# No necesitamos dividir en entrenamiento/validación aquí, solo queremos ver las imágenes y etiquetas.
try:
    dataset_to_visualize = image_dataset_from_directory(
        BASE_DATA_DIR,
        seed=123, # Opcional, pero bueno para consistencia si quieres repetir
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode='binary', # Importante que coincida con tu entrenamiento
        shuffle=True # Barajar para ver diferentes ejemplos si ejecutas varias veces
    )
except Exception as e:
    print(f"Error al cargar el dataset desde '{BASE_DATA_DIR}': {e}")
    print("Asegúrate de que la carpeta contenga subcarpetas para cada clase (ej. 'caballos_simple', 'no_caballo_simple').")
    exit()

class_names = dataset_to_visualize.class_names
print(f"Clases encontradas por TensorFlow (en orden alfabético): {class_names}")
print(f"Esto significa que la etiqueta 0 corresponde a '{class_names[0]}' y la etiqueta 1 a '{class_names[1]}'.")

# Tomar un lote de imágenes para visualizar
plt.figure(figsize=(10, 10))
for images, labels in dataset_to_visualize.take(1): # Tomar solo el primer lote
    for i in range(min(BATCH_SIZE, len(images))): # Mostrar hasta BATCH_SIZE imágenes o las que haya en el lote
        ax = plt.subplot( (BATCH_SIZE + 1) // 2, 2, i + 1) # Ajustar el layout de subplots
        plt.imshow(images[i].numpy().astype("uint8"))
        
        # Determinar el nombre de la clase basado en la etiqueta binaria
        # class_names[0] es para etiqueta 0, class_names[1] es para etiqueta 1
        actual_label_value = labels[i].numpy()
        
        # Si label_mode es 'binary', las etiquetas son 0.0 o 1.0 (flotantes)
        # Necesitamos convertirlas a enteros para usarlas como índices
        label_index = int(actual_label_value) 
        
        predicted_class_name = class_names[label_index]
        
        plt.title(f"Clase TF: {predicted_class_name} (Etiqueta: {actual_label_value})")
        plt.axis("off")

os.makedirs(MODEL_DIR, exist_ok=True)
preview_path = os.path.join(MODEL_DIR, PREVIEW_FILENAME)
try:
    plt.tight_layout() # Ajustar layout para evitar superposiciones
    plt.savefig(preview_path)
    print(f"🖼️ Imagen de previsualización del mini-dataset guardada en: {preview_path}")
    print("Por favor, abre esta imagen y verifica que las imágenes y las etiquetas ('Clase TF') coincidan.")
except ImportError:
    print("Matplotlib no está instalado. No se puede generar la imagen de previsualización.")
except Exception as e:
    print(f"No se pudo generar la imagen de previsualización: {e}")

