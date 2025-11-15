import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.layers import Input, Dropout, Dense, Flatten, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import RMSprop, Adam
# from sklearn.utils import class_weight # Comentado ya que no usaremos class_weight para el mini-dataset

# Parámetros
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 8 # Reducido el batch_size para un dataset pequeño
INITIAL_EPOCHS = 20 # Ajustado para el mini-dataset
FINE_TUNE_EPOCHS = 20 # Ajustado para el mini-dataset

# Rutas
BASE_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# --- RUTA CORREGIDA PARA BASE_DATA_DIR ---
# Asumiendo que tu carpeta mini_dataset está dentro de la carpeta 'data' de tu proyecto.
# Ejemplo: tu_proyecto/data/mini_dataset/
BASE_DATA_DIR = os.path.join(BASE_PROJECT_DIR, 'data', 'mini_dataset')
# Verifica que esta ruta sea exactamente:
# C:\Users\Santiago\Downloads\horse_recognition_project\horse_recognition_project\horse_recognition\data\mini_dataset
# --- FIN DE CORRECCIÓN DE RUTA ---

MODEL_DIR = os.path.join(BASE_PROJECT_DIR, 'model')
MODEL_FILENAME = 'modelo_caballo_mini_dataset.h5'
PLOT_FILENAME = 'training_history_mini_dataset.png'

print(f"Directorio base del mini-dataset: {BASE_DATA_DIR}")
print(f"Directorio donde se guardará el modelo del mini-dataset: {MODEL_DIR}")

# Verificar si el directorio del mini-dataset existe antes de continuar
if not os.path.exists(BASE_DATA_DIR) or not os.path.isdir(BASE_DATA_DIR):
    print(f"Error Crítico: El directorio del mini-dataset no se encontró en la ruta especificada: {BASE_DATA_DIR}")
    print("Por favor, verifica la ruta y la ubicación de tu carpeta 'mini_dataset'.")
    exit()


# 1. Carga de Datasets
# -----------------------------------------------------------------------------
print("Cargando conjunto de datos de entrenamiento del mini-dataset...")
try:
    train_data = image_dataset_from_directory(
        BASE_DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode='binary',
        shuffle=True
    )

    print("Cargando conjunto de datos de validación del mini-dataset...")
    val_data = image_dataset_from_directory(
        BASE_DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode='binary'
    )
except tf.errors.NotFoundError as e:
    print(f"Error al cargar los datasets: {e}")
    print(f"Asegúrate de que la carpeta '{BASE_DATA_DIR}' contenga subcarpetas para cada clase (ej. 'caballos_simple', 'no_caballo_simple').")
    exit()
except ValueError as e:
    print(f"Error de valor al cargar los datasets: {e}")
    print("Esto puede ocurrir si no hay suficientes imágenes para la división de validación con el batch_size actual,")
    print("o si las subcarpetas de clase no se encuentran o están vacías.")
    exit()


class_names = train_data.class_names
print(f"Clases encontradas en el mini-dataset: {class_names}")

print("Omitiendo cálculo de class_weight para el mini-dataset (asumiendo balance).")
class_weights_dict = None # No usaremos class_weight para el mini-dataset balanceado

# Optimizar rendimiento de entrada
train_data = train_data.prefetch(buffer_size=tf.data.AUTOTUNE)
val_data = val_data.prefetch(buffer_size=tf.data.AUTOTUNE)

# 2. Definir el Modelo Base Preentrenado (InceptionV3)
# -----------------------------------------------------------------------------
pre_trained_model_base = InceptionV3(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)
pre_trained_model_base.trainable = False
print("Modelo base InceptionV3 cargado y capas congeladas para el entrenamiento inicial de la cabeza.")

# 3. Añadir Capas Clasificadoras Personalizadas
# -----------------------------------------------------------------------------
last_desired_layer_name = 'mixed7'
try:
    last_layer_output = pre_trained_model_base.get_layer(last_desired_layer_name).output
    print(f"Usando la salida de la capa '{last_desired_layer_name}'.")
    x = Flatten(name='custom_flatten')(last_layer_output)
except ValueError:
    print(f"Advertencia: Capa '{last_desired_layer_name}' no encontrada con input_shape=({IMG_HEIGHT},{IMG_WIDTH},3). Usando GlobalAveragePooling2D.")
    x = GlobalAveragePooling2D(name='custom_global_avg_pool')(pre_trained_model_base.output)

x = Dense(512, activation='relu', name='custom_dense_1')(x)
x = Dropout(0.3, name='custom_dropout')(x)
x = Dense(1, activation='sigmoid', name='custom_output_sigmoid')(x)
model = Model(inputs=pre_trained_model_base.input, outputs=x, name='inceptionv3_mini_dataset')

# 4. Compilar y Entrenar las Capas Superiores (Primera Etapa)
# -----------------------------------------------------------------------------
model.compile(
    optimizer=RMSprop(learning_rate=0.00015),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("\n--- Resumen del Modelo ANTES del Fine-Tuning (solo capas superiores entrenables) ---")
model.summary()

early_stopping_initial = EarlyStopping(
    monitor='val_loss', patience=5, verbose=1, restore_best_weights=True
)

print(f"\nIniciando entrenamiento inicial de las capas superiores por {INITIAL_EPOCHS} épocas...")
history_initial = model.fit(
    train_data,
    validation_data=val_data,
    epochs=INITIAL_EPOCHS,
    callbacks=[early_stopping_initial]
    # class_weight=class_weights_dict, # Comentado para el mini-dataset
)
print("Entrenamiento inicial de las capas superiores completado.")

# 5. Preparar para Fine-Tuning
# -----------------------------------------------------------------------------
pre_trained_model_base.trainable = True
fine_tune_at_layer = 'mixed7' # Capa a partir de la cual descongelar
set_trainable = False
for layer in pre_trained_model_base.layers:
    if layer.name == fine_tune_at_layer:
        set_trainable = True
    if set_trainable:
        layer.trainable = True
    else:
        layer.trainable = False
num_trainable_base_layers = sum(1 for layer in pre_trained_model_base.layers if layer.trainable)
print(f"\nNúmero de capas entrenables en el modelo base después de descongelar (a partir de '{fine_tune_at_layer}'): {num_trainable_base_layers}")

# 6. Re-Compilar el Modelo para Fine-Tuning
# -----------------------------------------------------------------------------
model.compile(
    optimizer=Adam(learning_rate=1e-5), # Tasa de aprendizaje muy baja
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("\n--- Resumen del Modelo PARA Fine-Tuning ---")
model.summary()

# 7. Continuar el Entrenamiento (Fine-Tuning)
# -----------------------------------------------------------------------------
early_stopping_finetune = EarlyStopping(
    monitor='val_loss', patience=5, verbose=1, restore_best_weights=True
)

print(f"\nIniciando fine-tuning por {FINE_TUNE_EPOCHS} épocas adicionales...")
# Determinar cuántas épocas se corrieron en la fase inicial
initial_epochs_run = 0
if history_initial and history_initial.history.get('loss'):
    initial_epochs_run = len(history_initial.history['loss'])

history_fine_tune = model.fit(
    train_data,
    validation_data=val_data,
    epochs=initial_epochs_run + FINE_TUNE_EPOCHS, # Total de épocas a alcanzar
    initial_epoch=initial_epochs_run, # Empezar desde donde terminó la etapa anterior
    callbacks=[early_stopping_finetune]
    # class_weight=class_weights_dict, # Comentado para el mini-dataset
)
print("Fine-tuning completado.")

# 8. Guardar el Modelo Fine-Tuned
# -----------------------------------------------------------------------------
os.makedirs(MODEL_DIR, exist_ok=True)
model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
model.save(model_path)
print(f"✅ Modelo del Mini-Dataset entrenado y guardado correctamente en: {model_path}")

# 9. Combinar y Graficar Historiales
# -----------------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt

    acc = history_initial.history.get('accuracy', []) + history_fine_tune.history.get('accuracy', [])
    val_acc = history_initial.history.get('val_accuracy', []) + history_fine_tune.history.get('val_accuracy', [])
    loss = history_initial.history.get('loss', []) + history_fine_tune.history.get('loss', [])
    val_loss = history_initial.history.get('val_loss', []) + history_fine_tune.history.get('val_loss', [])

    if not acc:
        print("No hay suficiente historial para graficar (posiblemente EarlyStopping paró muy pronto o no hubo entrenamiento).")
    else:
        actual_epochs = len(acc)
        epochs_range = range(actual_epochs)

        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs_range, acc, label='Precisión Entrenamiento')
        plt.plot(epochs_range, val_acc, label='Precisión Validación')
        plt.legend(loc='lower right')
        plt.title('Precisión (Mini-Dataset InceptionV3)')
        plt.xlabel('Épocas Totales')
        plt.ylabel('Precisión')

        plt.subplot(1, 2, 2)
        plt.plot(epochs_range, loss, label='Pérdida Entrenamiento')
        plt.plot(epochs_range, val_loss, label='Pérdida Validación')
        plt.legend(loc='upper right')
        plt.title('Pérdida (Mini-Dataset InceptionV3)')
        plt.xlabel('Épocas Totales')
        plt.ylabel('Pérdida')
        
        plot_path = os.path.join(MODEL_DIR, PLOT_FILENAME)
        plt.savefig(plot_path)
        print(f"📈 Gráfica del historial (Mini-Dataset) guardada en: {plot_path}")

except ImportError:
    print("Matplotlib no está instalado. No se generarán gráficas.")
except Exception as e:
    print(f"No se pudo generar la gráfica del historial: {e}")

print("\n--- Proceso de entrenamiento con Mini-Dataset finalizado. ---")
print("--- Revisa la gráfica y prueba el modelo guardado. ---")
