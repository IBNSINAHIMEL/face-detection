import numpy as np
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from PIL import Image
import io

app = Flask(__name__)

# Load the trained model
model = tf.keras.models.load_model('best_model.keras')
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('L')  # grayscale
    img = img.resize((48, 48))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=-1)  # add channel dim
    img_array = np.expand_dims(img_array, axis=0)   # add batch dim
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    img_bytes = file.read()
    processed = preprocess_image(img_bytes)
    predictions = model.predict(processed)[0]
    predicted_class = class_names[np.argmax(predictions)]
    confidence = float(np.max(predictions))

    return jsonify({
        'class': predicted_class,
        'confidence': confidence,
        'probabilities': {name: float(p) for name, p in zip(class_names, predictions)}
    })

if __name__ == '__main__':
    app.run(debug=True)