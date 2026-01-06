# Configuration for Skin Lesion XAI Project

import os

# Paths
data_dir = os.path.join(os.path.dirname(__file__), '../data')
raw_data_dir = os.path.join(data_dir, 'raw/ISIC2019')
processed_data_dir = os.path.join(data_dir, 'processed')
models_dir = os.path.join(os.path.dirname(__file__), '../models')
lime_dir = os.path.join(os.path.dirname(__file__), '../lime_outputs')

# Classes (as per ISIC 2019)
CLASSES = [
    'AKIEC', 'BCC', 'BKL', 'DF', 'MEL', 'NV', 'SCC', 'VASC'
]
NUM_CLASSES = len(CLASSES)

# Training Hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 7

# Image Parameters
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Device
device = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') or os.environ.get('CUDA_PATH') else 'cpu'
 
# Skin / dermoscopic image validation settings
# If a validator model exists at models/dermoscope_detector.pt it will be used.
DERMOSCOPE_VALIDATOR = {
    'model_path': os.path.join(models_dir, 'dermoscope_detector.pt'),
    'use_model_if_exists': True,
    'model_confidence_threshold': 0.70,  # require >=70% confidence to accept as dermoscopic
}

# HSV heuristic thresholds (used when no validator model available)
HSV_HEURISTIC = {
    'hue_min': 0.0,
    'hue_max': 0.15,
    'sat_min': 0.05,
    'val_min': 0.2,
    'skin_ratio_min': 0.03,  # fraction of pixels matching skin-like criteria
    'min_dimension': 64,     # minimal acceptable smaller image dimension
    'max_aspect_ratio': 6.0, # max width/height ratio
}
