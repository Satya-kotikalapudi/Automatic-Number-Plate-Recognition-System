from flask import Flask, request, render_template, send_from_directory
import easyocr
import pytesseract
from PIL import Image, UnidentifiedImageError
import os
import cv2
import re

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Optional: Set Tesseract path manually if needed
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

reader = easyocr.Reader(['en'])

# Expanded correction map
def correct_plate(text):
    corrections = {
        'B': 'B',
        'S': 'S',
        'I': 'I',
        'O': 'O',
        'Q': 'Q',
        'L': 'L',
        'Z': 'Z',
        'G': 'G',
        'T': 'T',
        '1': '1',
        '4': '4',
        '7': '7'
    }
    corrected = ''.join(corrections.get(char, char) for char in text.upper())
    return corrected

# Optional: Validate plate format
def is_valid_plate(text):
    return re.match(r'^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$', text) is not None

# Tesseract fallback with error handling
def recognize_with_tesseract(image_path):
    config = '-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 --psm 7'
    try:
        text = pytesseract.image_to_string(Image.open(image_path), config=config)
        return text.strip().replace(" ", "").upper()
    except UnidentifiedImageError:
        print(f"Tesseract failed to open image: {image_path}")
        return ""
    except Exception as e:
        print(f"Tesseract error: {e}")
        return ""

# Extract best candidate from EasyOCR
def extract_best_plate(results):
    candidates = []
    for bbox, text, conf in results:
        cleaned = text.replace(" ", "").upper()
        print(f"Raw: {cleaned} (conf: {conf})")
        if len(cleaned) >= 6 and conf > 0.3:
            corrected = correct_plate(cleaned)
            print(f"→ Corrected: {corrected}")
            candidates.append((corrected, cleaned, conf))

    if not candidates:
        return 'No plate detected.', ''

    valid = [c for c in candidates if is_valid_plate(c[0])]
    best = sorted(valid or candidates, key=lambda x: x[2], reverse=True)[0]
    return best[0], best[1]

@app.route('/')
def index():
    return render_template('upload.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['image']
    if not file:
        return "No file uploaded", 400

    filename = file.filename
    original_filename = 'original_' + filename
    preprocessed_filename = 'preprocessed_' + filename

    original_path = os.path.join(UPLOAD_FOLDER, original_filename)
    preprocessed_path = os.path.join(UPLOAD_FOLDER, preprocessed_filename)

    file.save(original_path)

    img = cv2.imread(original_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    enhanced = cv2.equalizeHist(blurred)
    cv2.imwrite(preprocessed_path, enhanced)

    # Run EasyOCR on both images
    results_original = reader.readtext(original_path)
    results_preprocessed = reader.readtext(preprocessed_path)

    print("Original OCR:")
    for _, text, conf in results_original:
        print(f"→ {text} (conf: {conf})")

    print("Preprocessed OCR:")
    for _, text, conf in results_preprocessed:
        print(f"→ {text} (conf: {conf})")

    # Try EasyOCR first
    plate_text, raw_text = extract_best_plate(results_original + results_preprocessed)

    # Fallback to Tesseract if EasyOCR fails
    if plate_text == 'No plate detected.':
        print("Trying Tesseract as fallback...")
        tesseract_text = recognize_with_tesseract(original_path)
        print(f"Tesseract OCR: {tesseract_text}")
        if len(tesseract_text) >= 6:
            plate_text = correct_plate(tesseract_text)
            raw_text = tesseract_text

    return render_template(
        'result.html',
        plate_text=plate_text,
        raw_text=raw_text,
        original_file=original_filename,
        preprocessed_file=preprocessed_filename
    )

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)