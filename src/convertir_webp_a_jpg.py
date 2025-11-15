import os
from PIL import Image

def convertir_webp_en_directorio(directorio_raiz, formato_salida="JPEG"):
    """
    Recorre un directorio y sus subdirectorios en busca de archivos WEBP
    (o archivos que Pillow identifica como WEBP independientemente de su extensión)
    y los convierte al formato especificado (por defecto JPEG).

    Args:
        directorio_raiz (str): La ruta al directorio que contiene las imágenes.
        formato_salida (str): El formato al que se convertirán las imágenes (ej. "JPEG", "PNG").
    """
    formatos_a_buscar = ['WEBP'] # Formato interno que Pillow reporta
    extension_salida = ".jpg" if formato_salida == "JPEG" else ".png"

    print(f"Buscando imágenes para convertir en: {directorio_raiz}")
    archivos_convertidos = 0
    archivos_fallidos = 0

    for carpeta_actual, _, nombres_archivos in os.walk(directorio_raiz):
        for nombre_archivo in nombres_archivos:
            ruta_completa_original = os.path.join(carpeta_actual, nombre_archivo)
            nombre_base, extension_original = os.path.splitext(nombre_archivo)

            try:
                img = Image.open(ruta_completa_original)

                # Verificar si el formato detectado por Pillow es WEBP
                # O si la extensión original es .webp (por si acaso Pillow no lo detecta bien)
                if img.format and img.format.upper() in formatos_a_buscar or extension_original.lower() == ".webp":
                    print(f"Convirtiendo: {ruta_completa_original} (Formato detectado: {img.format})")

                    # Convertir a RGB si es necesario (especialmente para guardar como JPEG)
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    # Definir nueva ruta de archivo
                    # Se guarda con el mismo nombre base pero con la nueva extensión.
                    # Se reemplazará el archivo original si la nueva extensión es la misma que la original
                    # (ej. un .jpg que era WEBP se sobrescribirá como un .jpg que es JPEG).
                    # Si era .webp, se creará un nuevo .jpg y el .webp original permanecerá (se recomienda borrarlo después).
                    
                    nueva_ruta_completa = os.path.join(carpeta_actual, nombre_base + extension_salida)

                    img.save(nueva_ruta_completa, formato_salida, quality=90) # Calidad para JPEG
                    print(f"Guardado como: {nueva_ruta_completa}")
                    archivos_convertidos += 1

                    # Si el archivo original tenía una extensión diferente (ej. .webp) y no fue sobrescrito,
                    # considera eliminarlo después de verificar la conversión.
                    if ruta_completa_original != nueva_ruta_completa and extension_original.lower() == ".webp":
                        try:
                            os.remove(ruta_completa_original)
                            print(f"Archivo original WEBP eliminado: {ruta_completa_original}")
                        except Exception as e_remove:
                            print(f"Error al eliminar archivo WEBP original '{ruta_completa_original}': {e_remove}")
                
                img.close()

            except FileNotFoundError:
                print(f"Error: Archivo no encontrado (puede haber sido eliminado/movido): {ruta_completa_original}")
                archivos_fallidos +=1
            except (IOError, SyntaxError, Image.UnidentifiedImageError) as e:
                # Esto no debería pasar si verificar_imagenes.py ya los filtró, pero por si acaso.
                print(f"Error al abrir o identificar '{ruta_completa_original}': {e}")
                archivos_fallidos +=1
            except Exception as e:
                print(f"Error inesperado procesando '{ruta_completa_original}': {e}")
                archivos_fallidos +=1
                if 'img' in locals() and img: # Asegurarse que img existe y está abierta
                    img.close()


    print(f"\nConversión completada.")
    print(f"Archivos convertidos exitosamente: {archivos_convertidos}")
    print(f"Archivos que fallaron al procesar/convertir: {archivos_fallidos}")

# --- CONFIGURACIÓN ---
# Ruta a la carpeta 'data' que contiene 'caballos' y 'no_caballo'
try:
    directorio_actual_script = os.path.dirname(os.path.abspath(__file__))
    directorio_base_proyecto = os.path.abspath(os.path.join(directorio_actual_script, '..'))
    directorio_datos_a_convertir = os.path.join(directorio_base_proyecto, "data")
except NameError:
    print("Advertencia: __file__ no está definido. Usando el directorio de trabajo actual para las rutas relativas.")
    directorio_actual_script = os.getcwd()
    directorio_base_proyecto = os.path.abspath(os.path.join(directorio_actual_script, '..'))
    directorio_datos_a_convertir = os.path.join(directorio_base_proyecto, "data")


if __name__ == "__main__":
    if not os.path.exists(directorio_datos_a_convertir) or not os.path.isdir(directorio_datos_a_convertir):
        print(f"ERROR CRÍTICO: El directorio de datos a convertir no existe o no es un directorio: {directorio_datos_a_convertir}")
    else:
        convertir_webp_en_directorio(directorio_datos_a_convertir, formato_salida="JPEG")
        print("\n--- ¡Proceso de conversión finalizado! ---")
        print("--- RECUERDA: Vuelve a ejecutar 'verificar_imagenes.py' para asegurar que todo esté correcto. ---")
        print("--- Y luego intenta entrenar tu modelo de nuevo. ---")
