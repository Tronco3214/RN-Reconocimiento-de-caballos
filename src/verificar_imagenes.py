import os
from PIL import Image # Pillow se importa como PIL

def encontrar_imagenes_problematicas(ruta_directorio):
    """
    Escanea un directorio en busca de archivos que no son imágenes válidas
    o están corruptos.
    """
    archivos_problematicos = []
    # Extensiones comunes que Pillow debería poder manejar. TensorFlow es más restrictivo.
    # TensorFlow específicamente menciona JPEG, PNG, GIF, BMP.
    # Pillow puede abrir más, pero nos enfocamos en lo que TensorFlow necesita.
    print(f"Escaneando directorio: {ruta_directorio}")
    if not os.path.isdir(ruta_directorio):
        print(f"Error: El directorio '{ruta_directorio}' no existe o no es un directorio.")
        return archivos_problematicos

    for raiz, _, archivos in os.walk(ruta_directorio):
        for nombre_archivo in archivos:
            ruta_completa_archivo = os.path.join(raiz, nombre_archivo)
            try:
                # Intentar abrir la imagen
                img = Image.open(ruta_completa_archivo)
                # Verificar si es una imagen válida (comprueba corrupción básica)
                img.verify()
                img.close() # Es importante cerrar la imagen después de verify()

                # Para una verificación más robusta, intenta cargar los datos de la imagen.
                # verify() a veces no es suficiente.
                img = Image.open(ruta_completa_archivo)
                img.load() # Intenta cargar la imagen en memoria
                
                # Comprobar si el formato es uno de los que TensorFlow explícitamente soporta
                # Esto es una comprobación adicional, ya que Image.open puede abrir más formatos.
                if img.format.upper() not in ['JPEG', 'PNG', 'GIF', 'BMP']:
                    print(f"ADVERTENCIA: Formato '{img.format}' en '{ruta_completa_archivo}' podría no ser directamente soportado por TensorFlow sin conversiones.")
                    # No lo añadimos como problemático aún si se pudo cargar, pero es una advertencia.
                
                img.close() # Cerrar la imagen

            except (IOError, SyntaxError, Image.UnidentifiedImageError) as e:
                # Estos errores indican que Pillow no pudo identificar/abrir el archivo como imagen
                print(f"ERROR: Archivo problemático encontrado: {ruta_completa_archivo} - {e}")
                archivos_problematicos.append(ruta_completa_archivo)
            except Exception as e:
                # Captura cualquier otro error inesperado durante el procesamiento del archivo
                print(f"ERROR INESPERADO con el archivo: {ruta_completa_archivo} - {e}")
                archivos_problematicos.append(ruta_completa_archivo)
    return archivos_problematicos

# --- CONFIGURA ESTAS RUTAS ---
# Asume que este script (verificar_imagenes.py) está en la carpeta 'src'
# y la carpeta 'data' está un nivel arriba.
try:
    directorio_actual_script = os.path.dirname(os.path.abspath(__file__))
    directorio_base_proyecto = os.path.abspath(os.path.join(directorio_actual_script, '..'))
    directorio_datos_principal = os.path.join(directorio_base_proyecto, "data")
except NameError:
    # __file__ no está definido si se ejecuta en algunos entornos interactivos,
    # así que usamos el directorio de trabajo actual como fallback.
    print("Advertencia: __file__ no está definido. Usando el directorio de trabajo actual para las rutas relativas.")
    directorio_actual_script = os.getcwd() # Usar directorio actual si __file__ no está disponible
    # Asumimos que el script se ejecuta desde la carpeta 'src'
    directorio_base_proyecto = os.path.abspath(os.path.join(directorio_actual_script, '..'))
    directorio_datos_principal = os.path.join(directorio_base_proyecto, "data")


# Nombres de las carpetas de clase DENTRO de directorio_datos_principal
# Asegúrate de que estos nombres coincidan EXACTAMENTE con tus carpetas.
nombres_carpetas_clases = ["caballos", "no_caballo"] # ¡AJUSTA ESTO SI ES DIFERENTE!
# --- FIN DE LA CONFIGURACIÓN DE RUTAS ---

todos_problematicos_global = []

if not os.path.exists(directorio_datos_principal) or not os.path.isdir(directorio_datos_principal):
    print(f"ERROR CRÍTICO: El directorio de datos principal no existe o no es un directorio: {directorio_datos_principal}")
    print("Por favor, ajusta 'directorio_datos_principal' o la estructura de tu proyecto.")
else:
    print(f"Directorio de datos principal a escanear: {directorio_datos_principal}")
    for nombre_carpeta_clase in nombres_carpetas_clases:
        ruta_clase_a_escanear = os.path.join(directorio_datos_principal, nombre_carpeta_clase)
        if os.path.exists(ruta_clase_a_escanear) and os.path.isdir(ruta_clase_a_escanear):
            print(f"\n--- Buscando imágenes problemáticas en: {ruta_clase_a_escanear} ---")
            problematicos_en_clase = encontrar_imagenes_problematicas(ruta_clase_a_escanear)
            todos_problematicos_global.extend(problematicos_en_clase)
        else:
            print(f"ADVERTENCIA: La carpeta de clase especificada no existe o no es un directorio: {ruta_clase_a_escanear}")

if not todos_problematicos_global:
    print("\n--- No se encontraron archivos de imagen problemáticos automáticamente en las carpetas de clase especificadas. ---")
else:
    print("\n--- Resumen de archivos problemáticos encontrados: ---")
    for f_problematico in todos_problematicos_global: # Corregido: f_problematico en lugar de f
        print(f_problematico)
