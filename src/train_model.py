import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, Model # Se añadió Model
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.layers import Input, Dropout, Dense, GlobalAveragePooling2D # Se añadieron Dense y GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.utils import class_weight
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input # ¡Importación clave!

# Ruta a los datos (tu dataset completo)
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
print(f"Directorio base de datos: {base_dir}")

# Parámetros del modelo y entrenamiento
img_height, img_width = 150, 150
batch_size = 32 
epochs_head = 25          # Épocas para entrenar solo la cabeza clasificadora
epochs_finetune = 25      # Épocas para el ajuste fino (total = epochs_head + epochs_finetune)
initial_learning_rate = 0.001 # Tasa de aprendizaje para la cabeza
finetune_learning_rate = 1e-5 # Tasa de aprendizaje muy baja para el ajuste fino

# --- Carga de datasets y cálculo de pesos de clase (código original) ---
print("Cargando conjunto de datos de entrenamiento (paso 1 para conteo)...")
train_data_for_count = image_dataset_from_directory(
    base_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode='binary',
    shuffle=False 
)

print("Cargando conjunto de datos de validación (datos crudos)...")
val_data_raw = image_dataset_from_directory( # Renombrado a val_data_raw
    base_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode='binary'
)

class_names = train_data_for_count.class_names
print(f"Clases encontradas (entrenamiento): {class_names}") # Debería ser ['caballos', 'no_caballo'] o como se llamen tus carpetas
if val_data_raw.class_names:
    print(f"Clases encontradas (validación): {val_data_raw.class_names}")

train_labels = []
num_train_samples_class_0 = 0
num_train_samples_class_1 = 0
print("Calculando pesos de clase iterando sobre train_data_for_count...")
for _, labels_batch in train_data_for_count: # Iterar sobre los lotes
    # Asegurarse de que labels_batch sea un tensor antes de llamar a numpy()
    if isinstance(labels_batch, tf.Tensor):
        numpy_labels = labels_batch.numpy().flatten()
        train_labels.extend(numpy_labels)
        num_train_samples_class_0 += np.sum(numpy_labels == 0)
        num_train_samples_class_1 += np.sum(numpy_labels == 1)
    else:
        # Si ya es un array numpy (menos probable con tf.data.Dataset)
        train_labels.extend(labels_batch.flatten())
        num_train_samples_class_0 += np.sum(labels_batch == 0)
        num_train_samples_class_1 += np.sum(labels_batch == 1)

train_labels = np.array(train_labels)
print(f"Muestras de entrenamiento para clase 0 ('{class_names[0]}'): {num_train_samples_class_0}")
print(f"Muestras de entrenamiento para clase 1 ('{class_names[1]}'): {num_train_samples_class_1}")

class_weights_dict = None
if num_train_samples_class_0 > 0 and num_train_samples_class_1 > 0 and len(np.unique(train_labels)) > 1 :
    class_weights_values = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights_dict = dict(enumerate(class_weights_values))
    print(f"Pesos de clase calculados para el entrenamiento: {class_weights_dict}")
else:
    print("Advertencia: No se pudieron calcular los pesos de clase. Verifique la distribución de clases en el conjunto de entrenamiento.")
    print(f"Clases únicas encontradas en etiquetas de entrenamiento: {np.unique(train_labels)}")


# --- Recargar train_data para el entrenamiento (datos crudos) ---
print("Recargando conjunto de datos de entrenamiento para el modelo (datos crudos)...")
train_data_raw = image_dataset_from_directory( # Renombrado a train_data_raw
    base_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    label_mode='binary',
    shuffle=True
)

# --- Preprocesamiento y Aumentación de Datos ---
# Capa de Aumentación de Datos (sin reescalado aquí, se hará con preprocess_input)
data_augmentation_layers = models.Sequential(
    [
        # layers.Rescaling(1./255), # ELIMINADO - preprocess_input se encargará de esto
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ],
    name="data_augmentation"
)

# Función para aplicar aumento y luego el preprocesamiento de InceptionV3
def augment_then_preprocess(image, label):
    image = tf.cast(image, tf.float32) 
    image = data_augmentation_layers(image, training=True) 
    return preprocess_input(image), label # Aplicar preprocesamiento de InceptionV3

# Función para aplicar solo preprocesamiento (para datos de validación)
def preprocess_only(image, label):
    image = tf.cast(image, tf.float32)
    return preprocess_input(image), label

# Aplicar las funciones de preprocesamiento a los datasets
train_data = train_data_raw.map(augment_then_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
val_data = val_data_raw.map(preprocess_only, num_parallel_calls=tf.data.AUTOTUNE)

train_data = train_data.prefetch(buffer_size=tf.data.AUTOTUNE)
val_data = val_data.prefetch(buffer_size=tf.data.AUTOTUNE)
print("Aumentación y preprocesamiento de InceptionV3 aplicados a los datasets.")

# --- Definición del Modelo InceptionV3 ---
# 1. Modelo Base
input_tensor = Input(shape=(img_height, img_width, 3)) 
# La entrada al modelo base ya estará preprocesada por el mapeo del dataset

base_model = InceptionV3(
    input_tensor=input_tensor, 
    weights='imagenet',
    include_top=False # No incluir la capa clasificadora de ImageNet
)
base_model.trainable = False # Congelar la base inicialmente
print("Modelo base InceptionV3 cargado y capas congeladas.")

# 2. Añadir Cabeza Clasificadora Personalizada
x = base_model.output
x = GlobalAveragePooling2D(name='avg_pool')(x)
x = Dropout(0.3, name='head_dropout')(x) # Un poco de dropout antes de la capa densa final
x = Dense(1, activation='sigmoid', name='predictions')(x) # Capa de salida sigmoide

model = Model(inputs=input_tensor, outputs=x, name='InceptionV3_Caballos_Clasificador')

# Compilación del modelo (Etapa 1: Entrenar la cabeza)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=initial_learning_rate),
    loss='binary_crossentropy',
    metrics=['accuracy']
)
model.summary()

# Callback de EarlyStopping para la cabeza
early_stopping_head_cb = EarlyStopping(
    monitor='val_loss',
    patience=10, 
    verbose=1,
    restore_best_weights=True
)

# Entrenamiento del modelo (Etapa 1: Solo la cabeza)
print("\n--- Iniciando entrenamiento de la cabeza del modelo ---")
history_head = model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs_head,
    callbacks=[early_stopping_head_cb],
    class_weight=class_weights_dict
)
print("--- Entrenamiento de la cabeza completado. ---")

# --- Etapa 2: Fine-tuning (Ajuste Fino) ---
base_model.trainable = True # Descongelar el modelo base


layers_to_unfreeze_from_block = 'mixed7' # Puedes ajustar esto: 'mixed5', 'mixed6', 'mixed7', 'mixed8', 'mixed9'
fine_tune_at_index = -1

for i, layer in enumerate(base_model.layers):
    if layer.name.startswith(layers_to_unfreeze_from_block):
        fine_tune_at_index = i
        break

if fine_tune_at_index != -1:
    print(f"Descongelando capas de InceptionV3 desde el índice {fine_tune_at_index} ({base_model.layers[fine_tune_at_index].name}) en adelante.")
    for layer in base_model.layers[:fine_tune_at_index]:
        layer.trainable = False
else:
    print(f"Advertencia: No se encontró el bloque '{layers_to_unfreeze_from_block}'. Todas las capas base de InceptionV3 podrían permanecer entrenables o congeladas según la configuración anterior.")
    # Si no se encuentra el bloque, por seguridad, podrías optar por no descongelar más,
    # o descongelar un número fijo de capas finales. Aquí, si no se encuentra,
    # el estado de `base_model.trainable = True` anterior hará que todo sea entrenable.

# Recompilar el modelo para el ajuste fino con una tasa de aprendizaje muy baja
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=finetune_learning_rate), 
    loss='binary_crossentropy',
    metrics=['accuracy']
)
print("\nResumen del modelo para fine-tuning:")
model.summary() 

early_stopping_finetune_cb = EarlyStopping(
    monitor='val_loss',
    patience=10, # Paciencia para el ajuste fino
    verbose=1,
    restore_best_weights=True
)

print("\n--- Iniciando ajuste fino del modelo ---")
# Asegurarse de que initial_epoch se maneje correctamente si history_head está vacío (early stopping en la primera época)
start_epoch_finetune = 0
if history_head.epoch: # Comprobar si history_head.epoch no está vacío
    start_epoch_finetune = history_head.epoch[-1] + 1


history_finetune = model.fit(
    train_data,
    validation_data=val_data,
    epochs=epochs_head + epochs_finetune, # Número total de épocas para el ciclo de ajuste fino
    initial_epoch=start_epoch_finetune, # Continuar desde la última época de la cabeza
    callbacks=[early_stopping_finetune_cb],
    class_weight=class_weights_dict
)
print("--- Ajuste fino completado. ---")

# Guardar el modelo final entrenado
model_dir = os.path.join(os.path.dirname(__file__), '..', 'model')
os.makedirs(model_dir, exist_ok=True)

final_model_name = 'modelo_caballo_inception_full_PREPROCESSED.h5'
model_path = os.path.join(model_dir, final_model_name)
model.save(model_path)
print(f"✅ Modelo final (con ajuste fino y preprocess) guardado en: {model_path}")

# Graficar historial de entrenamiento combinado
try:
    import matplotlib.pyplot as plt

    acc = history_head.history['accuracy']
    val_acc = history_head.history['val_accuracy']
    loss = history_head.history['loss']
    val_loss = history_head.history['val_loss']

    # Añadir historial del ajuste fino si existe
    if 'accuracy' in history_finetune.history:
        acc += history_finetune.history['accuracy']
        val_acc += history_finetune.history['val_accuracy']
        loss += history_finetune.history['loss']
        val_loss += history_finetune.history['val_loss']

    actual_epochs = len(acc)
    epochs_range = range(actual_epochs)

    plt.figure(figsize=(14, 5)) # Un poco más ancho para la línea vertical
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Precisión Entrenamiento')
    plt.plot(epochs_range, val_acc, label='Precisión Validación')
    if history_head.epoch and len(history_head.epoch) < actual_epochs: # Solo si el ajuste fino ocurrió y hubo épocas de cabeza
        plt.axvline(x=history_head.epoch[-1], color='gray', linestyle='--', label='Inicio Ajuste Fino')
    plt.legend(loc='lower right')
    plt.title('Precisión (InceptionV3 Full Preprocessed)')
    plt.xlabel('Épocas')
    plt.ylabel('Precisión')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Pérdida Entrenamiento')
    plt.plot(epochs_range, val_loss, label='Pérdida Validación')
    if history_head.epoch and len(history_head.epoch) < actual_epochs: # Solo si el ajuste fino ocurrió y hubo épocas de cabeza
        plt.axvline(x=history_head.epoch[-1], color='gray', linestyle='--', label='Inicio Ajuste Fino')
    plt.legend(loc='upper right')
    plt.title('Pérdida (InceptionV3 Full Preprocessed)')
    plt.xlabel('Épocas')
    plt.ylabel('Pérdida')
    
    plot_final_name = 'training_history_inception_full_PREPROCESSED.png'
    plot_path = os.path.join(model_dir, plot_final_name)
    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"📈 Gráfica del historial de entrenamiento guardada en: {plot_path}")

except ImportError:
    print("Matplotlib no está instalado. No se generarán gráficas del historial de entrenamiento.")
except Exception as e:
    print(f"No se pudo generar la gráfica del historial: {e}")
