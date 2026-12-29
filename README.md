# 🩺 AI DermaSense – Skin Disease Classification System

AI DermaSense is an academic deep learning project that classifies skin images into seven categories using a MobileNetV2-based model. It provides a simple web interface developed with Flask for uploading images and viewing AI-generated predictions.

## ✨ Features

- Upload skin images through a web interface.
- AI-based skin image classification.
- Display predicted category and confidence score.
- View uploaded image alongside prediction results.
- Automatically download trained model files from Hugging Face.

## 🔬 Supported Categories

1. Acne
2. Chickenpox
3. Eczema
4. Pityriasis Rosea
5. Psoriasis
6. Tinea
7. Vitiligo

## 🛠️ Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- Flask
- NumPy
- HTML, CSS, JavaScript
- Bootstrap
- Hugging Face

## 🧠 Model

The project uses MobileNetV2 with transfer learning for image classification.

**Model files:** [Hugging Face Repository](https://huggingface.co/AiswaryaRNair/ai-dermasense-skin-classifier)

The application automatically downloads the trained model and class labels when first executed.

## 📁 Project Structure

```text
Skin-disease-detection-classification/
├── app.py
├── train_model.py
├── requirements.txt
├── .gitignore
├── README.md
├── screenshots/
│   ├── home-page.png
│   ├── image-upload.png
│   └── prediction-result.png
├── templates/
│   ├── index.html
│   └── result.html
└── static/
    ├── favicon.png
    └── uploads/
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/AishwaryaRN/Skin-disease-detection-classification.git
cd Skin-disease-detection-classification
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment (Windows)**

```powershell
.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
python app.py
```

**6. Open in your browser**

```text
http://127.0.0.1:5000
```

## ⚠️ Disclaimer

This project is developed for academic and educational purposes only. The predictions are AI-generated image classifications and should not be considered medical diagnoses or a substitute for professional dermatological advice.

## 📸 Application Screenshots

### Home Page
![Home Page](screenshots/Homepage.png)

### Image Upload
![Image Upload](screenshots/image-upload.png)

### Prediction Result
![Prediction Result](screenshots/prediction-result.png.png)
