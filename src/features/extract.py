import torch
import torchvision.transforms as T
from torchvision import models
def segment_waveform(image_path: Path) -> np.ndarray:
    """Segment the ECG waveform region from the image using simple image processing.
    Returns a cropped numpy array (grayscale).
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    # Threshold to binary
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Assume largest contour is the waveform area
    if not contours:
        return img
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    # Heuristic: ignore tiny regions
    if w * h < 0.05 * img.shape[0] * img.shape[1]:
        return img
    cropped = img[y:y+h, x:x+w]
    return cropped


def extract_cnn_features(image_path: Path, model=None, device=None) -> np.ndarray:
    """Extract CNN features from the segmented waveform using a pretrained ResNet18 backbone."""
    # Load model if not provided
    if model is None:
        model = models.resnet18(pretrained=True)
        model.fc = torch.nn.Identity()  # remove final classifier
        model.eval()
    if device is None:
        device = torch.device('cpu')
    # Segment waveform
    waveform = segment_waveform(image_path)
    # Convert to 3-channel PIL image
    from PIL import Image
    pil_img = Image.fromarray(waveform).convert('RGB')
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model(input_tensor).cpu().numpy().flatten()
    return feats
"""Feature extraction utilities for ECG report images.

This module extracts two types of features:
- OCR-extracted numeric/text fields from the report text
- simple image-statistics (intensity, edges)

The OCR step uses pytesseract when available. For unit tests, the parsing
function `parse_report_text` can be tested in isolation with a text sample.
"""
from typing import Dict, Optional
import re
from pathlib import Path
import numpy as np
import cv2
import logging

try:
    import pytesseract
except Exception:
    pytesseract = None

logger = logging.getLogger(__name__)


def parse_report_text(text: str) -> Dict[str, Optional[float]]:
    """Parse common numeric and categorical fields from report text.

    Returns a dict with keys for the expected fields. Missing numeric values are None.
    """
    # simple helpers
    def _find_float(pattern, txt):
        m = re.search(pattern, txt, flags=re.IGNORECASE)
        if not m:
            return None
        try:
            return float(m.group(1))
        except Exception:
            return None

    def _find_label(pattern, txt):
        m = re.search(pattern, txt, flags=re.IGNORECASE)
        if m:
            return m.group(1).strip().lower()
        return None

    out = {}
    out["patient_age_years"] = _find_float(r"age[:\s]*([0-9]{1,3})", text)
    out["patient_sex"] = _find_label(r"sex[:\s]*(male|female|m|f)", text)
    out["heart_rate_bpm"] = _find_float(r"heart rate[:\s]*([0-9]{1,3})", text)
    out["pr_interval_ms"] = _find_float(r"pr[:\s]*([0-9]{1,3})", text)
    out["qrs_duration_ms"] = _find_float(r"qrs[:\s]*([0-9]{1,3})", text)
    out["qt_interval_ms"] = _find_float(r"qt[:\s]*([0-9]{1,3})", text)
    out["qtc_interval_ms"] = _find_float(r"qtc[:\s]*([0-9]{1,3})", text)
    out["p_axis_deg"] = _find_float(r"p ?axis[:\s]*(-?[0-9]{1,3})", text)
    out["qrs_axis_deg"] = _find_float(r"qrs ?axis[:\s]*(-?[0-9]{1,3})", text)
    out["t_axis_deg"] = _find_float(r"t ?axis[:\s]*(-?[0-9]{1,3})", text)
    out["rhythm_label"] = _find_label(r"rhythm[:\s]*([a-z_ ]+)", text)
    out["bundle_branch_block_type"] = _find_label(r"(rbbb|lbbb|bundle branch block)", text)
    out["fascicular_block_type"] = _find_label(r"(lafb|lpfb|fascicular)", text)
    out["has_left_atrial_enlargement"] = _find_label(r"left atrial enlargement[:\s]*(yes|no|probable)", text)
    out["has_recent_inferior_infarct"] = _find_label(r"recent inferior infarct[:\s]*(yes|no)", text)
    out["has_st_elevation"] = _find_label(r"st elevation[:\s]*(yes|no)", text)
    out["has_t_wave_abnormality"] = _find_label(r"t wave abnormal[:\s]*(yes|no)", text)
    out["rv5_mv"] = _find_float(r"rv5[:\s]*([0-9]+\.?[0-9]*)", text)
    out["sv5_mv"] = _find_float(r"sv1|sv5[:\s]*([0-9]+\.?[0-9]*)", text)
    return out


def extract_image_stats(image_path: Path) -> Dict[str, float]:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")
    stats = {}
    stats["mean_intensity"] = float(np.mean(img))
    stats["std_intensity"] = float(np.std(img))
    edges = cv2.Canny(img, 50, 150)
    stats["edge_count"] = int(edges.sum() / 255)
    # simple histogram-based features
    hist = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
    # normalize
    hist = hist / (hist.sum() + 1e-9)
    for i, h in enumerate(hist.tolist()):
        stats[f"hist_{i}"] = float(h)
    return stats


def extract_features(image_path: Path, ocr_text: Optional[str] = None) -> Dict[str, Optional[float]]:
    """Extract combined features from an ECG image path.

    If `ocr_text` is provided, it will be parsed instead of running OCR.
    """
    features = {}
    if ocr_text is None:
        if pytesseract is None:
            logger.warning("pytesseract not available — OCR fields will be empty")
            ocr_text = ""
        else:
            ocr_text = pytesseract.image_to_string(str(image_path))
    text_fields = parse_report_text(ocr_text)
    features.update(text_fields)
    img_stats = extract_image_stats(image_path)
    features.update(img_stats)
    # Add CNN features (ResNet18 on segmented waveform)
    try:
        cnn_feats = extract_cnn_features(image_path)
        for i, v in enumerate(cnn_feats):
            features[f"cnn_{i}"] = float(v)
    except Exception as e:
        logger.warning(f"CNN feature extraction failed: {e}")
    return features
"""Feature extraction utilities for ECG scanned reports.

This module focuses on extracting structured numeric/text features from the scanned report using OCR
and a few simple image-based features for the waveform region.

Design notes:
- OCR extraction is implemented via `pytesseract.image_to_string` but an `ocr_fn` parameter is accepted
  so tests can inject a dummy OCR without requiring Tesseract binary.
- Image features are simple and robust (histogram, edge density, HOG-like gradient energy).
"""
from typing import Dict, Callable, Optional
import numpy as np
from PIL import Image, ImageOps
import cv2
import re

try:
    import pytesseract
except Exception:
    pytesseract = None  # tests can inject ocr_fn to bypass


def ocr_text_from_image(img: Image.Image, ocr_fn: Optional[Callable] = None) -> str:
    """Return OCR text from a PIL Image. If `ocr_fn` is provided, calls that instead of pytesseract.
    """
    if ocr_fn is not None:
        return ocr_fn(img)
    if pytesseract is None:
        raise RuntimeError("pytesseract is not available; provide ocr_fn for tests or install pytesseract/tesseract")
    return pytesseract.image_to_string(img)


_number_re = re.compile(r"([0-9]{1,3}(?:\.[0-9]+)?)")


def extract_numeric_fields(text: str) -> Dict[str, Optional[float]]:
    """Parse the OCR text for numeric fields listed in the project request.

    This is a forgiving parser that looks for keywords followed by numbers. Not perfect, but works for
    scanned reports where fields like 'Heart rate: 72 bpm' exist.
    """
    text_lower = text.lower()
    fields = {
        'patient_age_years': None,
        'heart_rate_bpm': None,
        'pr_interval_ms': None,
        'qrs_duration_ms': None,
        'qt_interval_ms': None,
        'qtc_interval_ms': None,
        'p_axis_deg': None,
        'qrs_axis_deg': None,
        't_axis_deg': None,
        'rv5_mv': None,
        'sv5_mv': None,
    }

    lookup = {
        'patient_age_years': ['age', 'years'],
        'heart_rate_bpm': ['heart rate', 'hr', 'bpm'],
        'pr_interval_ms': ['pr interval'],
        'qrs_duration_ms': ['qrs duration', 'qrs'],
        'qt_interval_ms': ['qt interval'],
        'qtc_interval_ms': ['qtc'],
        'p_axis_deg': ['p axis', 'p-axis'],
        'qrs_axis_deg': ['qrs axis', 'qrs-axis'],
        't_axis_deg': ['t axis', 't-axis'],
        'rv5_mv': ['rv5', 'r v5'],
        'sv5_mv': ['sv1 s5', 'sv1', 'sv5', 's v1'],
    }

    for field, keys in lookup.items():
        for key in keys:
            if key in text_lower:
                # find first number after the key
                idx = text_lower.find(key)
                after = text_lower[idx: idx + 80]
                m = _number_re.search(after)
                if m:
                    try:
                        fields[field] = float(m.group(1))
                    except Exception:
                        fields[field] = None
                    break
    return fields


def image_basic_features(img: Image.Image) -> Dict[str, float]:
    """Compute simple image-based features from the PIL Image.

    Returns: mean, std, edge_density, gradient_energy
    """
    arr = np.asarray(img.convert('L'))
    mean = float(arr.mean())
    std = float(arr.std())
    # edges via Canny
    edges = cv2.Canny(arr.astype('uint8'), 50, 150)
    edge_density = float((edges > 0).sum()) / arr.size
    # gradient energy
    gx = cv2.Sobel(arr.astype('float32'), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(arr.astype('float32'), cv2.CV_32F, 0, 1, ksize=3)
    gradient_energy = float((gx**2 + gy**2).sum() / arr.size)
    return {
        'img_mean': mean,
        'img_std': std,
        'edge_density': edge_density,
        'gradient_energy': gradient_energy,
    }


def extract_features_from_image_file(path: str, ocr_fn: Optional[Callable] = None) -> Dict[str, Optional[float]]:
    """High-level helper: open an image, run OCR and image features, and merge numeric fields."""
    img = Image.open(path)
    # increase contrast for OCR
    img_for_ocr = ImageOps.autocontrast(img.convert('L'))
    text = ocr_text_from_image(img_for_ocr, ocr_fn=ocr_fn)
    numeric = extract_numeric_fields(text)
    img_feats = image_basic_features(img)
    out = {}
    out.update(numeric)
    out.update(img_feats)
    return out
