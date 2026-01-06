# Skin Lesion Classification with Explainable AI (LIME)

This repository implements the IEEE Access 2022 paper:

**“A Deep Learning Approach Based on Explainable Artificial Intelligence for Skin Lesion Classification”**

using ResNet-18 and LIME for the ISIC 2019 dataset.

## Project Structure

```
skin_lesion_xai/├── data/│   ├── raw/ISIC2019/│   ├── processed/├── models/├── lime_outputs/├── src/│   ├── config.py│   ├── dataset.py│   ├── preprocessing.py│   ├── augmentation.py│   ├── model.py│   ├── train.py│   ├── evaluate.py│   ├── explain_lime.py│   └── utils.py├── app.py (optional demo)├── requirements.txt└── README.md
```

## Problem Statement

Automatic classification of skin lesions using deep learning, with post-hoc explainability via LIME, to assist dermatologists in diagnosis.

## Dataset

-   **ISIC 2019**: 25,331 dermoscopic images, 8 classes (AKIEC, BCC, BKL, DF, MEL, NV, SCC, VASC)
-   Severe class imbalance handled as per the paper

## Methodology

-   **Preprocessing**: ROI cropping, zero-padding, resize (224x224), normalization (ImageNet stats)
-   **Augmentation**: Random flip, rotation, crop, color jitter
-   **Model**: ResNet-18 (ImageNet pretrained), 8-class head, transfer learning, fine-tuning
-   **Training**: Adam, lr=0.0001, batch=32, epochs=25-30, weighted loss, early stopping, CUDA
-   **Evaluation**: Accuracy, Precision, Recall, F1, Confusion Matrix
-   **Explainability**: LIME for superpixel-based explanations

## How to Run

1.  Download ISIC 2019 dataset to `data/raw/ISIC2019/`
2.  Install requirements: `pip install -r requirements.txt`
3.  Preprocess and augment data: `python src/preprocessing.py`
4.  Train: `python src/train.py​`
5.  Evaluate: `python src/evaluate.py`
6.  Generate explanations: `python src/explain_lime.py`
7.  (Optional) Run demo app: `python app.py`
 
## Dermoscope Validator (optional)

This repository includes an optional small validator to detect whether an uploaded image is a dermoscopic skin image. If present, the Flask app will use it to reject clearly irrelevant uploads (screenshots, icons, non-skin photos).

1. Prepare an ImageFolder dataset with two classes:
        - `data/validator/dermoscope/` — dermoscopic images
        - `data/validator/non_dermoscope/` — non-dermoscopic / irrelevant images

2. Train the validator (saves `models/dermoscope_detector.pt`):

```bash
# from project root
python src/train_validator.py --data-dir data/validator --epochs 8 --batch-size 16
```

3. After training, restart the Flask app. The app will auto-load `models/dermoscope_detector.pt` and use it to validate uploads.

Notes:
- The validator is optional — if the model file is not present, the app falls back to a lightweight HSV heuristic configurable in `src/config.py`.
- Tune `src/config.py` -> `DERMOSCOPE_VALIDATOR['model_confidence_threshold']` and `HSV_HEURISTIC` thresholds if you see false accepts/rejects.

## Dieases Full Names

1. AKIEC: Actinic Keratoses and Intraepithelial Carcinoma / Bowen's disease
2. BCC: Basal Cell Carcinoma
3. BKL: Benign Keratosis-like Lesions (includes solar lentigines, seborrheic keratoses, and lichen-planus like keratoses)
4. DF: Dermatofibroma
5. MEL: Melanoma
6. NV: Nevi / Melanocytic Nevus (moles)
7. SCC: Squamous Cell Carcinoma
8. VASC: Vascular Lesions (includes angiomas, angiokeratomas, pyogenic granulomas, and hemorrhage)

## Commands to Run Project

1. Open Project folder and In Location path Type `CMD` Hit Enter.Then Enter this Command and run it.
   
               
    
          code .
2. Now the files will open in `Visual Studio Code`, then search for Terminal and  Execute the remaining All `cmd` .
          
       
        
         I. python -m venv venv


        II. venv\scripts\activate


        III.  python flask_app.py

See each script for more details.

## References

-   [IEEE Access Paper](https://ieeexplore.ieee.org/document/9746140)
-   [ISIC 2019 Dataset](https://challenge2019.isic-archive.com/)