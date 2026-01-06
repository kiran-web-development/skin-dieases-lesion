

import os
import sys
import torch
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from lime import lime_image
from skimage.segmentation import mark_boundaries, slic
from skimage.morphology import remove_small_objects, closing, square
from skimage.color import rgb2hsv
from skimage.measure import label, regionprops
import io
import base64
from torchvision import transforms
from PIL import ImageDraw, ImageFont

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import (
    models_dir,
    CLASSES,
    device,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    lime_dir,
    DERMOSCOPE_VALIDATOR,
    HSV_HEURISTIC,
)
from torchvision import models as tv_models
from model import get_resnet18_model
from utils import ensure_dir

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'bmp'}

ensure_dir(UPLOAD_FOLDER)
ensure_dir(lime_dir)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global model and preprocessor
model = None
preprocess = None
validator_model = None
validator_preprocess = None

def load_model():
    """Load the trained model"""
    global model
    model = get_resnet18_model(pretrained=False)
    model.load_state_dict(torch.load(os.path.join(models_dir, 'best_model.pt'), map_location=device))
    model = model.to(device)
    model.eval()

def get_preprocess():
    """Get preprocessing pipeline"""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def get_validator_preprocess():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def load_validator():
    """Load optional dermoscope validator model if available."""
    global validator_model, validator_preprocess
    try:
        path = DERMOSCOPE_VALIDATOR.get('model_path')
        use = DERMOSCOPE_VALIDATOR.get('use_model_if_exists', False)
        if not use or not path or not os.path.exists(path):
            return
        # Build a small MobileNetV2 binary classifier
        vm = tv_models.mobilenet_v2(pretrained=False)
        vm.classifier[1] = torch.nn.Linear(vm.last_channel, 2)
        vm.load_state_dict(torch.load(path, map_location=device))
        vm = vm.to(device)
        vm.eval()
        validator_model = vm
        validator_preprocess = get_validator_preprocess()
    except Exception:
        validator_model = None
        validator_preprocess = None

def allowed_file(filename):
    """Check if file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict(img):
    """Predict class for image"""
    global preprocess
    if preprocess is None:
        preprocess = get_preprocess()
    
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)
        prob = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred = np.argmax(prob)
    return pred, prob

def explain_with_lime(img_np):
    """Generate a simple LIME explanation image (no UI options).

    Returns a base64-encoded PNG of the image with LIME-marked boundaries.
    """
    global preprocess
    if preprocess is None:
        preprocess = get_preprocess()

    def batch_predict(images):
        batch = []
        for im in images:
            im_pil = Image.fromarray(im.astype(np.uint8))
            batch.append(preprocess(im_pil).unsqueeze(0))
        batch = torch.cat(batch).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    # Use SLIC segmentation for better-aligned superpixels and increase samples
    def segmentation_fn(image):
        return slic(image, n_segments=150, compactness=10, sigma=1, start_label=1)

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        img_np,
        classifier_fn=batch_predict,
        top_labels=1,
        hide_color=0,
        num_samples=2000,
        segmentation_fn=segmentation_fn,
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],  # type: ignore
        positive_only=True,
        num_features=8,
        hide_rest=False,
    )

    # Post-process mask to keep largest connected positive region (likely lesion)
    try:
        labeled_mask = label(mask)
        props = regionprops(labeled_mask)
        if len(props) > 1:
            areas = [p.area for p in props]
            largest_label = props[int(np.argmax(areas))].label
            mask2 = (labeled_mask == largest_label)
            mask2 = closing(mask2, square(3))
            mask2 = remove_small_objects(mask2, min_size=50)
        else:
            mask2 = mask
    except Exception:
        mask2 = mask

    marked_image = mark_boundaries(temp, mask2)
    marked_image = (marked_image * 255).astype(np.uint8)
    img_pil = Image.fromarray(marked_image)

    buf = io.BytesIO()
    img_pil.save(buf, format='PNG')
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()

def validator_predict(img_pil):
    """Run optional validator model; returns (is_skin_like:bool, confidence:float)
    If validator not available, returns (True, 1.0) to accept by default.
    """
    global validator_model, validator_preprocess
    if validator_model is None or validator_preprocess is None:
        return True, 1.0
    try:
        tensor = validator_preprocess(img_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = validator_model(tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        # assume class 1 == dermoscopic
        conf = float(probs[1])
        return conf >= DERMOSCOPE_VALIDATOR.get('model_confidence_threshold', 0.7), conf
    except Exception:
        return True, 1.0

@app.route('/')
def index():
   
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_route():
    
    try:
        # Check if file is in request
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: ' + ', '.join(ALLOWED_EXTENSIONS)}), 400
        
        # Read and process image
        try:
            img = Image.open(file.stream).convert('RGB')
        except Exception:
            return jsonify({'error': 'Uploaded file is not a valid image.'}), 400
        img_np = np.array(img)

        # Preferentially use a validator model if available
        img_pil = Image.fromarray(img_np)
        is_skin, conf = validator_predict(img_pil)
        if not is_skin:
            # Fallback to HSV heuristic for an additional sanity check
            try:
                small = img_pil.resize((100, 100))
                small_np = np.array(small) / 255.0
                hsv = rgb2hsv(small_np)
                hue = hsv[:, :, 0]
                sat = hsv[:, :, 1]
                val = hsv[:, :, 2]
                hmin = HSV_HEURISTIC.get('hue_min', 0.0)
                hmax = HSV_HEURISTIC.get('hue_max', 0.15)
                smin = HSV_HEURISTIC.get('sat_min', 0.05)
                vmin = HSV_HEURISTIC.get('val_min', 0.2)
                skin_mask = (hue >= hmin) & (hue <= hmax) & (sat >= smin) & (val >= vmin)
                skin_ratio = float(np.mean(skin_mask))
                if skin_ratio < HSV_HEURISTIC.get('skin_ratio_min', 0.03):
                    return jsonify({'error': 'Uploaded image does not appear to be a dermoscopic skin image.'}), 400
            except Exception:
                return jsonify({'error': 'Uploaded image failed validation checks.'}), 400
        
        # Predict
        pred_class, probabilities = predict(img)
        pred_name = CLASSES[pred_class]
        confidence = float(probabilities[pred_class]) * 100
        
        # Generate LIME explanation (default behavior)
        lime_img_b64 = explain_with_lime(img_np)
        
        # Prepare results
        probs_dict = {CLASSES[i]: float(probabilities[i]) * 100 for i in range(len(CLASSES))}
        probs_sorted = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
        
        # Convert input image to base64
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        input_img_b64 = base64.b64encode(buf.getvalue()).decode()
        
        return jsonify({
            'success': True,
            'predicted_class': pred_name,
            'confidence': confidence,
            'all_probabilities': probs_sorted,
            'input_image': f'data:image/png;base64,{input_img_b64}',
            'lime_explanation': f'data:image/png;base64,{lime_img_b64}'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    
    return jsonify({'status': 'ok', 'model': 'loaded' if model is not None else 'not_loaded'})

if __name__ == '__main__':
    print("Loading model...")
    load_model()
    print("Loading optional validator (if present)...")
    load_validator()
    print("Model loaded successfully!")
    print("Starting Flask app on http://127.0.0.1:5000")
    app.run(debug=True, host='127.0.0.1', port=5000)
