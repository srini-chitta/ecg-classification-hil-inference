from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from pathlib import Path

import os
import tempfile
import pandas as pd
import logging

# Import ML code from your package
from ecg_classification.features.extract import extract_features
from ecg_classification.models.classifier import load_model

ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg'}
MODEL_PATH = 'models/selected_model.pkl'


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model = load_model(MODEL_PATH)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def convert_pdf_to_png(pdf_path):
    from pdf2image import convert_from_path
    logger.info(f"Converting PDF to PNG: {pdf_path}")
    images = convert_from_path(pdf_path)
    out_path = os.path.splitext(pdf_path)[0] + '.png'
    images[0].save(out_path, 'PNG')
    logger.info(f"Saved PNG: {out_path}")
    return out_path

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    prediction = None
    features = None
    filename = None
    if request.method == 'POST':
        file = request.files['file']
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            logger.info(f"Received file: {filename}, saved to {file_path}")
            # Convert PDF to PNG if needed
            if filename.lower().endswith('.pdf'):
                img_path = convert_pdf_to_png(file_path)
            else:
                img_path = file_path
            logger.info(f"Image path for feature extraction: {img_path}")
            # Extract features and predict
            feats = extract_features(img_path)
            logger.info(f"Extracted features: {feats}")
            X = pd.DataFrame([feats]).fillna(0)
            logger.info(f"Feature DataFrame: {X}")
            pred = model.predict(X)[0]
            logger.info(f"Model prediction: {pred}")
            if pred == 'normal':
                prediction = 'Normal'
            else:
                prediction = 'Not Normal'
            features = X.iloc[0].to_dict()
            # Clean up temp files
            os.remove(file_path)
            if img_path != file_path and os.path.exists(img_path):
                os.remove(img_path)
    return render_template('index.html', prediction=prediction, features=features, filename=filename)

if __name__ == '__main__':
    app.run(debug=True)
