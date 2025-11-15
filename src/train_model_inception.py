import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications.inception_v3 import InceptionV3
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.layers import Input, Dropout, Dense, Flatten, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import RMSprop, Adam # Adam también es una buena opción para fine-tuning
from sklearn.utils import class_weight

# Parámetros
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 32
INITIAL_EPOCHS = 25 # Épocas para entrenar solo las capas superiores (puede ser ajustado por EarlyStopping)
FINE_TUNE_EPOCHS = 25 # Épocas para el fine-tuning (puede ser ajustado por EarlyStopping)
# Total de épocas será INITIAL_EPOCHS + FINE_TUNE_EPOCHS, pero EarlyStopping puede intervenir.

# Rutas
BASE_PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE_DATA_DIR = os.path.join(BASE_PROJECT_DIR, 'data')
MODEL_DIR = os.path.join(BASE_PROJECT_DIR, 'model')
MODEL_FILENAME = 'modelo_caballo_inception_finetuned.h5' # Nuevo nombre para el modelo fine-tuned
PLOT_FILENAME = 'training_history_inception_finetuned.png'

print(f"Directorio base de datos: {BASE_DATA_DIR}")
print(f"Directorio donde se guardará el modelo: {MODEL_DIR}")

# 1. Carga de Datasets
# -----------------------------------------------------------------------------
print("Cargando conjunto de datos de entrenamiento (paso 1 para conteo)...")
train_data_for_count = image_dataset_from_directory(
    BASE_DATA_DIR, validation_split=0.2, subset="training", seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE, label_mode='binary', shuffle=False
)
print("Cargando conjunto de datos de validación...")
val_data = image_dataset_from_directory(
    BASE_DATA_DIR, validation_split=0.2, subset="validation", seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE, label_mode='binary'
)
class_names = train_data_for_count.class_names
print(f"Clases encontradas: {class_names}")

train_labels = np.concatenate([y for x, y in train_data_for_count], axis=0).flatten()
print(f"Muestras de entrenamiento para clase 0 ('{class_names[0]}'): {np.sum(train_labels == 0)}")
print(f"Muestras de entrenamiento para clase 1 ('{class_names[1]}'): {np.sum(train_labels == 1)}")

class_weights_dict = None
if len(np.unique(train_labels)) == 2: # Asegurarse que ambas clases están presentes
    class_weights_values = class_weight.compute_class_weight(
        class_weight='balanced', classes=np.unique(train_labels), y=train_labels
    )
    class_weights_dict = dict(enumerate(class_weights_values))
    print(f"Pesos de clase calculados: {class_weights_dict}")
else:
    print("Advertencia: No se pudieron calcular los pesos de clase (una o ambas clases no tienen suficientes muestras).")

print("Recargando conjunto de datos de entrenamiento para el modelo...")
train_data = image_dataset_from_directory(
    BASE_DATA_DIR, validation_split=0.2, subset="training", seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE, label_mode='binary', shuffle=True
)
train_data = train_data.prefetch(buffer_size=tf.data.AUTOTUNE)
val_data = val_data.prefetch(buffer_size=tf.data.AUTOTUNE)

# 2. Definir el Modelo Base Preentrenado (InceptionV3)
# -----------------------------------------------------------------------------
pre_trained_model_base = InceptionV3(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)
pre_trained_model_base.trainable = False # Congelar la base inicialmente

print("Modelo base InceptionV3 cargado y capas congeladas para el entrenamiento inicial de la cabeza.")

# 3. Añadir Capas Clasificadoras Personalizadas
# -----------------------------------------------------------------------------
last_desired_layer_name = 'mixed7'
try:
    last_layer_output = pre_trained_model_base.get_layer(last_desired_layer_name).output
    print(f"Usando la salida de la capa '{last_desired_layer_name}'.")
    x = Flatten(name='custom_flatten')(last_layer_output)
except ValueError:
    print(f"Advertencia: Capa '{last_desired_layer_name}' no encontrada. Usando GlobalAveragePooling2D.")
    x = GlobalAveragePooling2D(name='custom_global_avg_pool')(pre_trained_model_base.output)

x = Dense(512, activation='relu', name='custom_dense_1')(x) # Reducida la densidad
x = Dropout(0.3, name='custom_dropout')(x) # Ajustado el dropout
x = Dense(1, activation='sigmoid', name='custom_output_sigmoid')(x)
model = Model(inputs=pre_trained_model_base.input, outputs=x, name='inceptionv3_transfer_learning')

# 4. Compilar y Entrenar las Capas Superiores (Primera Etapa)
# -----------------------------------------------------------------------------
model.compile(
    optimizer=RMSprop(learning_rate=0.00015), # Tasa de aprendizaje para las capas superiores
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("\n--- Resumen del Modelo ANTES del Fine-Tuning (solo capas superiores entrenables) ---")
model.summary()

early_stopping_initial = EarlyStopping(
    monitor='val_loss', patience=10, verbose=1, restore_best_weights=True
)

print(f"\nIniciando entrenamiento inicial de las capas superiores por {INITIAL_EPOCHS} épocas...")
history_initial = model.fit(
    train_data,
    validation_data=val_data,
    epochs=INITIAL_EPOCHS,
    callbacks=[early_stopping_initial],
    class_weight=class_weights_dict
)
print("Entrenamiento inicial de las capas superiores completado.")

# Guardar el mejor resultado de esta primera etapa (opcional, pero útil para comparar)
# model.save(os.path.join(MODEL_DIR, 'modelo_caballo_inception_top_layers.h5'))

# 5. Preparar para Fine-Tuning
# -----------------------------------------------------------------------------
# Descongelar algunas de las últimas capas de InceptionV3.
# Cuántas capas descongelar es un hiperparámetro. Empecemos descongelando
# las capas a partir del bloque 'mixed7' (si se usó) o un número similar de capas finales.
# Si 'mixed7' fue usada, todas las capas después de ella en la base también se descongelarán.
# Si se usó GlobalAveragePooling, descongelaremos un bloque de capas más profundo.

pre_trained_model_base.trainable = True # Descongelar toda la base primero

# Especificar cuántas capas desde el final queremos mantener congeladas.
# O, alternativamente, a partir de qué capa queremos descongelar.
# InceptionV3 tiene muchas capas. Descongelar 'mixed7' y todo lo posterior es una buena estrategia.
# El nombre 'mixed7' corresponde a la capa 228 aproximadamente (índice 227).
fine_tune_at_layer = 'mixed7' # O 'mixed6', 'mixed5' para descongelar más capas
# O un índice numérico, ej: 190 (para descongelar las últimas ~100 capas de InceptionV3)
# InceptionV3 tiene 311 capas en total (sin el top).
# 'mixed7' es la capa 228. Vamos a descongelar desde ahí.

set_trainable = False
for layer in pre_trained_model_base.layers:
    if layer.name == fine_tune_at_layer:
        set_trainable = True
    if set_trainable:
        layer.trainable = True
        print(f"Capa '{layer.name}' descongelada para fine-tuning.")
    else:
        layer.trainable = False

print(f"\nNúmero de capas en el modelo base: {len(pre_trained_model_base.layers)}")
# Contar capas entrenables en la base
num_trainable_base_layers = sum(1 for layer in pre_trained_model_base.layers if layer.trainable)
print(f"Número de capas entrenables en el modelo base después de descongelar: {num_trainable_base_layers}")


# 6. Re-Compilar el Modelo para Fine-Tuning
# -----------------------------------------------------------------------------
# Es crucial usar una tasa de aprendizaje MUY BAJA para el fine-tuning
# para no destruir las características aprendidas por el modelo base.
model.compile(
    optimizer=Adam(learning_rate=1e-5), # Tasa de aprendizaje muy baja (0.00001)
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("\n--- Resumen del Modelo PARA Fine-Tuning (capas base parcialmente entrenables) ---")
model.summary() # Verás más parámetros entrenables ahora

# 7. Continuar el Entrenamiento (Fine-Tuning)
# -----------------------------------------------------------------------------
early_stopping_finetune = EarlyStopping(
    monitor='val_loss', patience=10, verbose=1, restore_best_weights=True
)

print(f"\nIniciando fine-tuning por {FINE_TUNE_EPOCHS} épocas adicionales...")
# Necesitamos saber cuántas épocas ya se corrieron para continuar el historial correctamente
# initial_epochs_run = len(history_initial.history['loss']) # O usar el valor de early_stopping_initial.best_epoch si es más preciso

history_fine_tune = model.fit(
    train_data,
    validation_data=val_data,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS, # Total de épocas
    initial_epoch=len(history_initial.history['loss']), # Empezar desde donde terminó el entrenamiento anterior
    callbacks=[early_stopping_finetune],
    class_weight=class_weights_dict
)
print("Fine-tuning completado.")

# 8. Guardar el Modelo Fine-Tuned
# -----------------------------------------------------------------------------
os.makedirs(MODEL_DIR, exist_ok=True)
model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
model.save(model_path)
print(f"✅ Modelo Fine-Tuned entrenado y guardado correctamente en: {model_path}")

# 9. Combinar y Graficar Historiales
# -----------------------------------------------------------------------------
try:
    import matplotlib.pyplot as plt

    acc = history_initial.history['accuracy'] + history_fine_tune.history['accuracy']
    val_acc = history_initial.history['val_accuracy'] + history_fine_tune.history['val_accuracy']
    loss = history_initial.history['loss'] + history_fine_tune.history['loss']
    val_loss = history_initial.history['val_loss'] + history_fine_tune.history['val_loss']

    actual_epochs = len(acc)
    epochs_range = range(actual_epochs)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Precisión Entrenamiento')
    plt.plot(epochs_range, val_acc, label='Precisión Validación')
    plt.legend(loc='lower right')
    plt.title('Precisión (InceptionV3 Fine-Tuned)')
    plt.xlabel('Épocas Totales')
    plt.ylabel('Precisión')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Pérdida Entrenamiento')
    plt.plot(epochs_range, val_loss, label='Pérdida Validación')
    plt.legend(loc='upper right')
    plt.title('Pérdida (InceptionV3 Fine-Tuned)')
    plt.xlabel('Épocas Totales')
    plt.ylabel('Pérdida')
    
    plot_path = os.path.join(MODEL_DIR, PLOT_FILENAME)
    plt.savefig(plot_path)
    print(f"📈 Gráfica del historial de entrenamiento (Fine-Tuned) guardada en: {plot_path}")

except ImportError:
    print("Matplotlib no está instalado. No se generarán gráficas.")
except Exception as e:
    print(f"No se pudo generar la gráfica del historial: {e}")

print("\n--- Proceso de entrenamiento con Fine-Tuning finalizado. ---")
