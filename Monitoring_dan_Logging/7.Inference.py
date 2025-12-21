# Monitoring dan Logging/7.Inference.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import sys
import os

# Setup path agar bisa load model dari folder sebelah
# Asumsi: folder 'Membangun_model' ada di sebelah folder ini saat dijalankan
sys.path.append(os.path.join(os.path.dirname(__file__), 'Membangun_model'))

app = Flask(__name__)

# Load Model (Pastikan path model benar saat dijalankan nanti)
# Kita akan copy model_rf.joblib ke folder ini nanti biar gampang
MODEL_PATH = "model_rf.joblib" 

try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully")
except:
    print("Model not found. Pastikan file model_rf.joblib ada di folder ini.")

@app.route('/')
def home():
    return "Jakarta Air Quality Prediction API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Konversi JSON ke DataFrame sesuai fitur model
        df = pd.DataFrame(data)
        
        # Prediksi
        prediction = model.predict(df)
        
        return jsonify({
            'status': 'success',
            'prediction': int(prediction[0])
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)