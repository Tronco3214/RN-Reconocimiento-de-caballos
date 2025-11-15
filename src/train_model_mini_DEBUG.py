import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D # No Dropout inicialmente
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# Parámetros
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 4  # Si tienes ~25 imágenes por clase, 20% validación = 5 imágenes. Batch size <= 5.
                # Si tienes 30 imágenes por clase, 20% validación = 6 imágenes. Batch size <= 6.
                # Ajusta esto según el número de imágenes en tu validación del mini-dataset.
EPOCHS = 50     # EarlyStopping probablemente intervendrá.

# Rutas
BASE_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
# --- ¡IMPORTANTE! VERIFICA ESTA RUTA ---
# Debe apuntar a la carpeta que contiene 'caballos_simple' y 'no_caballo_simple'
BASE_DATA_DIR = os.path.join(BASE_PROJECT_DIR, 'data', 'mini_dataset') # Ajustado a tu última ruta
# BASE_DATA_DIR = r"C:\Users\Santiago\Downloads\horse_recognition_project\horse_recognition_project\mini_dataset" # Alternativa si está fuera
# --- FIN DE VERIFICACIÓN DE RUTA ---

MODEL_DIR = os.path.join(BASE_PROJECT_DIR, 'model')
MODEL_FILENAME = 'modelo_caballo_mini_DEBUG.h5'
PLOT_FILENAME = 'training_history_mini_DEBUG.png'

print(f"Directorio base del mini-dataset: {BASE_DATA_DIR}")
print(f"Directorio donde se guardará el modelo: {MODEL_DIR}")

if not os.path.exists(BASE_DATA_DIR) or not os.path.isdir(BASE_DATA_DIR):
    print(f"Error Crítico: El directorio del mini-dataset no se encontró en: {BASE_DATA_DIR}")
    exit()

# 1. Carga de Datasets
print("Cargando datos del mini-dataset...")
try:
    train_data = image_dataset_from_directory(
        BASE_DATA_DIR, validation_split=0.2, subset="training", seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE, label_mode='binary', shuffle=True
    )
    val_data = image_dataset_from_directory(
        BASE_DATA_DIR, validation_split=0.2, subset="validation", seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE, label_mode='binary'
    )
except Exception as e:
    print(f"Error al cargar los datasets desde '{BASE_DATA_DIR}': {e}")
    print("Asegúrate de que la carpeta contenga subcarpetas para cada clase (ej. 'caballos_simple', 'no_caballo_simple')")
    print("y que haya suficientes imágenes para la división de validación con el batch_size actual.")
    exit()

class_names = train_data.class_names
print(f"Clases encontradas en el mini-dataset: {class_names}")

train_data = train_data.prefetch(buffer_size=tf.data.AUTOTUNE)
val_data = val_data.prefetch(buffer_size=tf.data.AUTOTUNE)

# 2. Definir el Modelo Base Preentrenado (InceptionV3)
pre_trained_model_base = InceptionV3(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)
pre_trained_model_base.trainable = False # Congelar la base
print("Modelo base InceptionV3 cargado y capas congeladas.")

# 3. Añadir Capas Clasificadoras Personalizadas (MUY SIMPLES)
x = GlobalAveragePooling2D(name='custom_global_avg_pool')(pre_trained_model_base.output)
# x = Dropout(0.2)(x) # Eliminamos Dropout para la máxima simplicidad inicial
x = Dense(1, activation='sigmoid', name='custom_output_sigmoid')(x) # Capa de salida directa
model = Model(inputs=pre_trained_model_base.input, outputs=x, name='inceptionv3_mini_DEBUG')

# 4. Compilar el Modelo
model.compile(
    optimizer=Adam(learning_rate=1e-5), # Tasa de aprendizaje MUY BAJA
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# 5. Definir Callbacks
early_stopping_cb = EarlyStopping(
    monitor='val_loss', patience=10, verbose=1, restore_best_weights=True # Más paciencia con LR baja
)

# 6. Entrenar el Modelo (Solo capas superiores)
print(f"\nIniciando entrenamiento de las capas superiores por {EPOCHS} épocas...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[early_stopping_cb]
)
print("Entrenamiento de capas superiores completado.")

# 7. Guardar el Modelo Entrenado
os.makedirs(MODEL_DIR, exist_ok=True)
model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
model.save(model_path)
print(f"✅ Modelo del Mini-Dataset (DEBUG) entrenado y guardado en: {model_path}")

# 8. Graficar Historial de Entrenamiento
try:
    import matplotlib.pyplot as plt
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    if not acc:
        print("No hay suficiente historial para graficar.")
    else:
        actual_epochs = len(acc)
        epochs_range = range(actual_epochs)
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, acc, label='Precisión Entrenamiento')
        plt.plot(epochs_range, val_acc, label='Precisión Validación')
        plt.legend(loc='lower right')
        plt.title('Precisión (Mini-Dataset DEBUG)')
        plt.xlabel('Épocas')
        plt.ylabel('Precisión')

        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, loss, label='Pérdida Entrenamiento')
        plt.plot(epochs_range, val_loss, label='Pérdida Validación')
        plt.legend(loc='upper right')
        plt.title('Pérdida (Mini-Dataset DEBUG)')
        plt.xlabel('Épocas')
        plt.ylabel('Pérdida')
        
        plot_path = os.path.join(MODEL_DIR, PLOT_FILENAME)
        plt.savefig(plot_path)
        print(f"📈 Gráfica del historial (Mini-Dataset DEBUG) guardada en: {plot_path}")
except ImportError:
    print("Matplotlib no está instalado.")
except Exception as e:
    print(f"No se pudo generar la gráfica: {e}")

print("\n--- Proceso de entrenamiento con Mini-Dataset (DEBUG) finalizado. ---")
