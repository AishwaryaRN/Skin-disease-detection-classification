from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from huggingface_hub import hf_hub_download
import numpy as np
import os
import pickle

app = Flask(__name__)

# Hugging Face repository
REPO_ID = "AiswaryaRNair/ai-dermasense-skin-classifier"

# Download model
model_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="skin_model.h5"
)

# Download class labels
labels_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="class_labels.pkl"
)

# Load model
model = load_model(model_path)

# Load class labels
with open(labels_path, 'rb') as f:
    class_indices = pickle.load(f)

# Create class names list
class_names = [None] * len(class_indices)
for key, value in class_indices.items():
    class_names[value] = key

print("Detected classes:", class_names)

# ------------------ Home Page ------------------
@app.route('/')
def home():
    return render_template('index.html')

# ------------------ Prediction ------------------
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "Error: No file part in the request"

    img = request.files['file']

    if img.filename == '':
        return "Error: No file selected"

    UPLOAD_FOLDER = 'static/uploads/'
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    img_path = os.path.join(UPLOAD_FOLDER, img.filename)
    img.save(img_path)

    # Preprocess image
    img_obj = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img_obj)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    result = model.predict(img_array)
    pred_class_idx = np.argmax(result, axis=1)[0]
    pred_class = class_names[pred_class_idx]
    confidence = round(np.max(result) * 100, 2)

    return render_template('result.html',
                           prediction=pred_class,
                           confidence=confidence,
                           image=url_for('static', filename='uploads/' + img.filename))

# ------------------ Run App ------------------
if __name__ == '__main__':
    app.run(debug=True)
