import os
import firebase_admin
from firebase_admin import credentials, storage
from datetime import datetime

def initialize_firebase():
    if not firebase_admin._apps:
        cred = credentials.Certificate("firebase/firebase_key.json")  # Asegúrate de que la ruta es correcta.
        firebase_admin.initialize_app(cred, {
            'storageBucket': 'caballos-f8ebb.appspot.com'
        })

def download_images_from_firebase(local_dir="data"):
    """
    Descarga todas las imágenes (.jpg, .jpeg, .png) del bucket y las guarda en local, 
    clasificando en carpetas 'caballo' y 'no_caballo' según el nombre.
    """
    initialize_firebase()
    bucket = storage.bucket()
    blobs = bucket.list_blobs()
    for blob in blobs:
        if blob.name.lower().endswith(('.jpg', '.jpeg', '.png')):
            class_folder = "caballo" if "caballo" in blob.name.lower() else "no_caballo"
            folder_path = os.path.join(local_dir, class_folder)
            os.makedirs(folder_path, exist_ok=True)
            file_path = os.path.join(folder_path, os.path.basename(blob.name))
            blob.download_to_filename(file_path)
            print(f"📥 Descargada: {file_path}")

def upload_result_to_firebase(image_path, prediction):
    """
    Sube la imagen a Firebase Storage en la carpeta 'resultados' y guarda la predicción como metadata.
    """
    initialize_firebase()
    bucket = storage.bucket()
    
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # Se crea un nombre de archivo que incluye la hora para evitar sobrescribir
    filename = f"resultados/{os.path.basename(image_path).split('.')[0]}_{timestamp}.jpg"
    
    blob = bucket.blob(filename)
    blob.upload_from_filename(image_path)
    blob.metadata = {"prediction": prediction}
    blob.patch()

    print(f"✅ Imagen subida a Firebase Storage como: {filename}")
    print(f"🧠 Predicción guardada en metadata: {prediction}")
