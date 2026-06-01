import os
import io
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

CLASSES = ["butterfly", "cat", "chicken", "cow", "dog", "elephant", "horse", "sheep", "spider", "squirrel"]
LABELS_VN = ["Bướm", "Mèo", "Gà", "Bò", "Chó", "Voi", "Ngựa", "Cừu", "Nhện", "Sóc"]
ICONS = ["🦋", "🐱", "🐔", "🐮", "🐶", "🐘", "🐴", "🐑", "🕷️", "🐿️"]

def load_keras_model(filename, use_preprocess=False):
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        objects = {}
        if use_preprocess:
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            objects["preprocess_input"] = preprocess_input
        return tf.keras.models.load_model(path, custom_objects=objects, safe_mode=False)
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return None

print("Loading model...")
tl_model = load_keras_model("best_tl_model.keras", use_preprocess=True)
print("Model loaded successfully.")

@app.route("/")
def index():
    return render_template("index.html")

@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    if not file:
        return jsonify(error="Vui lòng tải lên một hình ảnh."), 400

    model = tl_model
    
    if model is None:
        return jsonify(error="Mô hình chưa được tải."), 500

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        input_shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
        
        img_h, img_w = input_shape[1], input_shape[2]
        img_resized = img.resize((img_w, img_h))
        
        img_array = tf.keras.preprocessing.image.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = model.predict(img_array, verbose=0)[0]
        top_idx = int(np.argmax(predictions))

        distribution = [
            {"name": LABELS_VN[i], "icon": ICONS[i], "prob": round(float(p) * 100, 2)}
            for i, p in enumerate(predictions)
        ]

        return jsonify(
            name=LABELS_VN[top_idx],
            name_en=CLASSES[top_idx].capitalize(),
            icon=ICONS[top_idx],
            confidence=round(float(predictions[top_idx]) * 100, 2),
            distribution=distribution
        )
    except Exception as e:
        return jsonify(error=f"Lỗi xử lý ảnh: {str(e)}"), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)