import re
from PIL import Image
import torch
import torchvision.transforms as T
from torchvision import models
import cv2
import numpy as np
import pytesseract

def parse_report_text(text_or_path):
	"""Parses ECG report text and extracts fields as a dict."""
	if isinstance(text_or_path, str) and ("\n" in text_or_path or ":" in text_or_path):
		text = text_or_path
	else:
		image = cv2.imread(str(text_or_path))
		if image is None:
			raise FileNotFoundError(f"Image not found: {text_or_path}")
		gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
		text = pytesseract.image_to_string(gray)
	out = {}
	# Age
	m = re.search(r"age[:\s]*([0-9]+)", text, re.IGNORECASE)
	if m:
		out["patient_age_years"] = int(m.group(1))
	# Sex
	m = re.search(r"sex[:\s]*([a-zA-Z]+)", text, re.IGNORECASE)
	if m:
		out["patient_sex"] = m.group(1).lower()
	# Heart Rate
	m = re.search(r"heart rate[:\s]*([0-9]+)", text, re.IGNORECASE)
	if m:
		out["heart_rate_bpm"] = int(m.group(1))
	return out

def extract_image_stats(image_path):
	"""Extracts basic image statistics from an ECG image."""
	image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
	if image is None:
		raise FileNotFoundError(f"Image not found: {image_path}")
	mean_intensity = float(np.mean(image))
	std_intensity = float(np.std(image))
	# Edge count using Canny
	edges = cv2.Canny(image, 100, 200)
	edge_count = int(np.sum(edges > 0))
	stats = {
		'mean_intensity': mean_intensity,
		'std_intensity': std_intensity,
		'edge_count': edge_count,
	}
	return stats

def extract_numeric_fields(text):
	"""Extracts numeric fields from OCR text."""
	fields = {}
	patterns = {
		'patient_age_years': r'age[:\s]*([0-9]+)',
		'heart_rate_bpm': r'heart rate[:\s]*([0-9]+)',
		'qrs_duration_ms': r'(qrs duration|qrs)[:\s]*([0-9]+)',
	}
	for k, pat in patterns.items():
		m = re.search(pat, text, re.IGNORECASE)
		if m:
			if k == 'qrs_duration_ms':
				fields[k] = float(m.group(2))
			else:
				fields[k] = float(m.group(1))
	return fields

def image_basic_features(img):
	"""Extracts basic features from a PIL image."""
	arr = np.array(img)
	feats = {
		'img_mean': float(np.mean(arr)),
		'img_std': float(np.std(arr)),
		'edge_density': float(np.sum(cv2.Canny(arr,100,200)) / arr.size)
	}
	return feats

def extract_features_from_image_file(image_path, ocr_fn=None):
	"""Extracts features from an image file, using OCR if provided."""
	img = Image.open(image_path)
	feats = image_basic_features(img)
	if ocr_fn is None:
		text = pytesseract.image_to_string(np.array(img))
	else:
		text = ocr_fn(img)
	feats.update(extract_numeric_fields(text))
	return feats

def extract_features(image_path, use_cnn=True, ocr_text=None):
	"""Extracts features from an ECG image using image stats, OCR, and optionally a CNN backbone."""
	features = extract_image_stats(image_path)
	# If ocr_text is provided, parse and add numeric fields
	if ocr_text is not None:
		features.update(extract_numeric_fields(ocr_text))
	if use_cnn:
		# Use ResNet18 as CNN backbone
		model = models.resnet18(weights=None)
		model.eval()
		img = cv2.imread(str(image_path))
		if img is None:
			raise FileNotFoundError(f"Image not found: {image_path}")
		img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		transform = T.Compose([
			T.ToPILImage(),
			T.Resize((224, 224)),
			T.ToTensor(),
			T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
		])
		input_tensor = transform(img).unsqueeze(0)
		with torch.no_grad():
			cnn_features = model(input_tensor).numpy().flatten()
		# Add first 10 CNN features for demonstration
		for i in range(10):
			features[f'cnn_{i}'] = float(cnn_features[i])
	return features
