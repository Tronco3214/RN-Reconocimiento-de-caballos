import os
import sys # Para manejar rutas de importación
from tensorflow.keras.models import load_model # Para la advertencia de ABSL
import tensorflow as tf # Para la advertencia de ABSL

# --- CONFIGURACIÓN: MODIFICA ESTA RUTA ---
# Especifica la ruta a la carpeta que quieres probar.
# Esta ruta puede ser absoluta, o relativa a la ubicación de este script.
# EJEMPLO 1: Probar las imágenes de entrenamiento de caballos (como antes)
# RUTA_CARPETA_PRUEBA = os.path.join("data", "caballos")
# EJEMPLO 2: Probar imágenes de entrenamiento de no_caballo
# RUTA_CARPETA_PRUEBA = os.path.join("data", "no_caballo")
# EJEMPLO 3: Probar una carpeta de prueba completamente nueva que hayas creado
# RUTA_CARPETA_PRUEBA = os.path.join("ruta", "a", "tu", "carpeta_de_prueba_especifica")
RUTA_CARPETA_PRUEBA = os.path.join("data", "caballos") # CAMBIA ESTO SEGÚN NECESITES

# Etiqueta esperada para las imágenes en la RUTA_CARPETA_PRUEBA
# Cambia esto si RUTA_CARPETA_PRUEBA contiene 'no_caballo' u otra cosa.
# O puedes hacerlo más dinámico si el nombre de la carpeta lo indica.
ETIQUETA_ESPERADA = 'caballo' # O 'no_caballo', 'otra_clase'
# Alternativa más dinámica para ETIQUETA_ESPERADA:
# if 'caballo' in RUTA_CARPETA_PRUEBA.lower():
# ETIQUETA_ESPERADA = 'caballo'
# else:
# ETIQUETA_ESPERADA = 'no_caballo' # o 'otra_clase' según tu predict.py
# --- FIN DE LA CONFIGURACIÓN ---

# Añadir la carpeta 'src' al path de Python para poder importar 'predict_image'
# Esto asume que batch_predict.py está en la carpeta raíz del proyecto (junto a 'src')
script_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(script_dir, 'src')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

try:
    from predict import predict_image
except ImportError:
    print("Error: No se pudo importar 'predict_image' desde 'src.predict'.")
    print(f"Asegúrate de que 'predict.py' esté en la carpeta '{src_dir}' y que batch_predict.py esté en la carpeta raíz del proyecto.")
    sys.exit(1)

# Construir la ruta absoluta a la carpeta de prueba
# Esto es más robusto si ejecutas el script desde diferentes ubicaciones.
folder_a_probar = os.path.abspath(RUTA_CARPETA_PRUEBA)

print(f"Intentando acceder a la carpeta: {folder_a_probar}")

if not os.path.isdir(folder_a_probar):
    print(f"Error: La carpeta especificada no existe o no es un directorio: {folder_a_probar}")
    print("Por favor, verifica la variable 'RUTA_CARPETA_PRUEBA' en el script.")
    sys.exit(1)

# Suprimir temporalmente la advertencia de ABSL sobre métricas no compiladas
# Esta advertencia es común al cargar un modelo solo para inferencia.
tf.get_logger().setLevel('ERROR') # Suprime INFO y WARNING de TensorFlow/ABSL
# O específicamente para absl:
# from absl import logging
# logging.set_verbosity(logging.ERROR)


print(f"Procesando imágenes en: {folder_a_probar}")
print(f"Etiqueta esperada para esta carpeta: {ETIQUETA_ESPERADA}")

try:
    images = [f for f in os.listdir(folder_a_probar) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
except FileNotFoundError:
    # Este bloque es por si acaso, aunque ya hicimos un check con isdir
    print(f"Error crítico: No se pudo listar la carpeta '{folder_a_probar}'. Verifique la ruta y permisos.")
    sys.exit(1)


if not images:
    print(f"No se encontraron imágenes (.jpg, .png, .jpeg) en la carpeta: {folder_a_probar}")
    sys.exit(0)

total = len(images)
correct = 0

print(f"Encontradas {total} imágenes para procesar.")

for i, img_name in enumerate(images):
    img_path = os.path.join(folder_a_probar, img_name)
    try:
        prediction = predict_image(img_path)
        print(f"[{i+1}/{total}] {img_name}: Predicción = {prediction} (Esperado = {ETIQUETA_ESPERADA})")

        if prediction.lower() == ETIQUETA_ESPERADA.lower():
            correct += 1
    except FileNotFoundError:
        print(f"Error: No se pudo leer la imagen: {img_path} (puede haber sido eliminada o renombrada durante la ejecución)")
    except Exception as e:
        print(f"Error al predecir la imagen {img_path}: {e}")


if total > 0:
    accuracy = (correct / total) * 100
    print(f"\n✅ Precisión en la carpeta '{os.path.basename(folder_a_probar)}': {accuracy:.2f}% ({correct}/{total} correctas)")
else:
    print("\nNo se procesaron imágenes.")

