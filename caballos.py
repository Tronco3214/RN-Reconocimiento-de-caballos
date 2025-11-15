from bing_image_downloader import downloader
# Para la clase "caballos"
downloader.download("caballo",
                    limit=1000, # Número de imágenes a intentar descargar
                    output_dir='dataset_images', # Carpeta donde se guardarán
                    adult_filter_off=True,
                    force_replace=False,
                    timeout=60,
                    filter="photo", # Puedes probar otros filtros como "clipart", "animatedgif"
                    verbose=True)
# Para la clase "no_caballos", necesitarás varias búsquedas
# Ejemplo: descargar imágenes de gatos
downloader.download("gato", limit=200, output_dir='dataset_images', adult_filter_off=True, force_replace=False, timeout=60, filter="photo", verbose=True)
# Ejemplo: descargar imágenes de perros
downloader.download("perro", limit=200, output_dir='dataset_images', adult_filter_off=True, force_replace=False, timeout=60, filter="photo", verbose=True)
# ... y así sucesivamente para tener variedad en tu clase "no_caballos"Ñ