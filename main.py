from src.predict import predict_image
from src.firebase_utils import upload_result_to_firebase

# Ruta de la imagen de prueba. Asegúrate de que la imagen exista en 'data/caballo'
image_path = "data/caballos/carros-deportivos-potencia.jpg" \
""

# Hacer la predicción
result = predict_image(image_path)
print(f"Resultado: {result}")

# Subir el resultado a Firebase Storage (descomenta la siguiente línea para habilitar la subida)
# upload_result_to_firebase(image_path, result)
