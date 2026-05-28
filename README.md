# Plant Disease Detection Using Images (PyTorch + Streamlit)

Detect plant leaf diseases using a PyTorch deep learning model with a beautiful Streamlit UI.

## Model
- **File:** `plant_disease_model.pth` (PyTorch model)
- **Input:** 224×224 RGB leaf images
- **Output:** Disease class prediction with confidence %

## Files

- [app.py](app.py) - Streamlit application
- [plant_disease_model.pth](plant_disease_model.pth) - Trained PyTorch model
- [class_map.json](class_map.json) - Disease mapping (reference only)
- [requirements.txt](requirements.txt) - Dependencies

## Quick Start

1. **Create virtual environment:**
```powershell
py -3 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

2. **Install dependencies:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

3. **Run app:**
```bash
streamlit run app.py
```

4. **Open browser:**
Navigate to `http://localhost:8501`

## Usage

1. App loads model automatically ✅
2. Upload a plant leaf image
3. Get disease prediction, confidence %, and recommended treatment

## Disease Classes

- **0:** Early Blight
- **1:** Late Blight  
- **2:** Healthy

## Customization

Edit the `disease_info` dictionary in [app.py](app.py) to:
- Change disease names
- Update medicine recommendations
- Add treatment advice

## Notes

- Model runs on CPU by default; CUDA/GPU supported automatically
- Image preprocessing: Resize to 224×224, normalize with ImageNet stats

