# NovaBot Final
from flask import Flask, request, jsonify
import pickle
import string
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import io
import numpy as np
from PIL import Image
import tensorflow as tf
from werkzeug.utils import secure_filename

app = Flask(__name__)

# =====================================================
# CARGA DE MODELOS NLP
# =====================================================
with open("modelos/modelo_texto.pkl", "rb") as archivo:
    modelo_nlp = pickle.load(archivo)

with open("modelos/vectorizador_tfidf.pkl", "rb") as archivo:
    vectorizador = pickle.load(archivo)

# =====================================================
# CARGA DE MODELO VISUAL (RESNET50)
# =====================================================
CLASES_VISION = ["Bebidas", "Botanas", "Lácteos"]
IMG_SIZE = (224, 224)
EXTENSIONES_PERMITIDAS = {"jpg", "jpeg", "png"}

modelo_vision = tf.keras.models.load_model("modelos/modelo_resnet50.keras")

# =====================================================
# CONFIGURACION Y LIMPIEZA DE TEXTO NLP
# =====================================================
stop_words = set(stopwords.words("spanish"))
stemmer = SnowballStemmer("spanish")

def limpiar_texto(texto):
    texto = texto.lower()
    texto = texto.translate(str.maketrans("", "", string.punctuation))
    tokens = texto.split()
    tokens = [palabra for palabra in tokens if palabra not in stop_words]
    tokens = [stemmer.stem(palabra) for palabra in tokens]
    return " ".join(tokens)

def extension_valida(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in EXTENSIONES_PERMITIDAS

# =====================================================
# ENDPOINTS
# =====================================================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "NovaBot API"
    }), 200

@app.route("/predict_text", methods=["POST"])
def predict_text():
    if not request.is_json:
        return jsonify({"error": "El cuerpo de la solicitud debe ser JSON"}), 400

    datos = request.get_json()
    texto = datos.get("texto", "")

    if not isinstance(texto, str) or not texto.strip():
        return jsonify({"error": "El campo 'texto' es obligatorio y no puede estar vacío"}), 400

    texto_limpio = limpiar_texto(texto)
    vector = vectorizador.transform([texto_limpio])
    prediccion = modelo_nlp.predict(vector)

    return jsonify({
        "texto": texto,
        "texto_limpio": texto_limpio,
        "intencion": str(prediccion[0])
    }), 200

@app.route("/predict_image", methods=["POST"])
def predict_image():
    if "imagen" not in request.files:
        return jsonify({"error": "Debes enviar un archivo en el campo 'imagen'"}), 400

    archivo = request.files["imagen"]
    if not archivo or archivo.filename == "":
        return jsonify({"error": "No se seleccionó ninguna imagen"}), 400

    nombre_seguro = secure_filename(archivo.filename)
    if not extension_valida(nombre_seguro):
        return jsonify({"error": "Formato no válido. Usa JPG, JPEG o PNG"}), 400

    try:
        img = Image.open(io.BytesIO(archivo.read())).convert("RGB")
        img_redimensionada = img.resize(IMG_SIZE)
        array_img = np.array(img_redimensionada, dtype=np.float32)
        array_img = tf.keras.applications.resnet50.preprocess_input(array_img)
        lote = np.expand_dims(array_img, axis=0)

        predicciones = modelo_vision.predict(lote, verbose=0)[0]
        indice = int(np.argmax(predicciones))
        confianza = float(predicciones[indice])

        return jsonify({
            "archivo": nombre_seguro,
            "categoria": CLASES_VISION[indice],
            "confianza": round(confianza, 4),
            "probabilidades": {
                CLASES_VISION[i]: round(float(predicciones[i]), 4)
                for i in range(len(CLASES_VISION))
            }
        }), 200
    except Exception as e:
        return jsonify({"error": f"No se pudo procesar la imagen: {str(e)}"}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)