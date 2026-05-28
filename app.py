import streamlit as st
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as transforms
from pathlib import Path
import traceback


st.set_page_config(
    page_title="Plant Disease Detection Using Images",
    page_icon="🌿",
    layout="wide",
)

st.title("🌿 Plant Disease Detection Using Images")
st.write("Upload a plant leaf image to detect disease using AI.")
st.info("📋 Steps: 1) Model loads automatically. 2) Upload a leaf image. 3) Get disease prediction with recommended treatment.")


# Disease mapping with classes
disease_info = {
    0: {
        "name": "Early Blight",
        "medicine": "Mancozeb / Chlorothalonil",
        "advice": "Remove infected leaves and spray fungicide every 7–10 days.",
    },
    1: {
        "name": "Late Blight",
        "medicine": "Metalaxyl + Mancozeb",
        "advice": "Avoid excess moisture and spray immediately.",
    },
    2: {
        "name": "Healthy",
        "medicine": "No medicine needed",
        "advice": "Plant is healthy. Continue normal care.",
    },
    3: {
        "name": "Leaf Spot",
        "medicine": "Copper-based fungicides",
        "advice": "Remove affected leaves; improve air circulation around plants.",
    },
    4: {
        "name": "Powdery Mildew",
        "medicine": "Sulfur or Potassium bicarbonate",
        "advice": "Apply fungicide at first sign; reduce humidity.",
    },
    5: {
        "name": "Rust",
        "medicine": "Tribasic copper sulfate",
        "advice": "Remove infected leaves; increase air flow.",
    },
    6: {
        "name": "Blight (General)",
        "medicine": "Broad-spectrum fungicide",
        "advice": "Isolate infected plants; maintain proper spacing.",
    },
}


def load_pytorch_model(model_path="plant_disease_model.pth"):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=device)
        
        # Try 1: Full model object
        if hasattr(checkpoint, "eval") and callable(getattr(checkpoint, "eval")):
            model = checkpoint
            model.eval()
            return model, device
        
        # Try 2: state_dict with metadata
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        # Try 3: Pure state_dict
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise ValueError("Unknown checkpoint format")
        
        # Inspect state_dict to infer model type
        st.info(f"Detected custom model. Inspecting architecture...")
        
        # Try different architectures in order
        models_to_try = []
        
        # Check for ResNet18 patterns
        if any("layer1.0.conv1" in k for k in state_dict.keys()):
            from torchvision.models import resnet18
            models_to_try.append(("ResNet18", lambda: resnet18(weights=None)))
        
        # Check for simple CNN patterns (fewer layers)
        fc_keys = [k for k in state_dict.keys() if "fc" in k or "classifier" in k]
        
        # Try EfficientNet
        try:
            from torchvision.models import efficientnet_b0
            models_to_try.append(("EfficientNet-B0", lambda: efficientnet_b0(weights=None)))
        except:
            pass
        
        # Try VGG16
        try:
            from torchvision.models import vgg16
            models_to_try.append(("VGG16", lambda: vgg16(weights=None)))
        except:
            pass
        
        # Try with simpler custom model
        class CustomCNN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 64, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(64, 128, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(128, 256, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(256, 512, 3, padding=1),
                    torch.nn.ReLU(),
                )
                self.avgpool = torch.nn.AdaptiveAvgPool2d((1, 1))
                self.fc = torch.nn.Linear(512, 3)
            
            def forward(self, x):
                x = self.features(x)
                x = self.avgpool(x)
                x = torch.flatten(x, 1)
                x = self.fc(x)
                return x
        
        models_to_try.append(("CustomCNN", CustomCNN))
        
        # Try to load with each model
        for model_name, model_fn in models_to_try:
            try:
                model = model_fn()
                model.to(device)
                model.load_state_dict(state_dict, strict=False)
                model.eval()
                st.success(f"✅ Model loaded as {model_name}")
                return model, device
            except Exception as e:
                continue
        
        # If all fail, show debugging info
        st.error("Could not match model architecture. Showing debug info:")
        st.write("State dict keys (first 20):", list(state_dict.keys())[:20])
        return None, device
        
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.error(traceback.format_exc())
        return None, None


def predict_disease(image, model, device):
    try:
        # Standard ImageNet preprocessing
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])
        ])
        
        img_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
        
        return predicted_class.item(), confidence.item(), probabilities.detach().cpu().numpy()
    except Exception as e:
        st.error(f"Prediction error: {e}\n{traceback.format_exc()}")
        return None, None, None


# Load model once
model, device = load_pytorch_model()

if model is None:
    st.error("❌ Model failed to load. Ensure `plant_disease_model.pth` is in the app folder.")
    st.stop()

st.success("✅ Model loaded successfully!")

# Upload image
uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    # Predict first
    class_idx, confidence, probs = predict_disease(image, model, device)
    
    # Show disease name prominently first
    if class_idx is not None:
        disease_data = disease_info.get(class_idx, {"name": "Unknown", "medicine": "N/A", "advice": "N/A"})
        
        st.markdown("---")
        st.markdown(f"## 🌿 **Disease Detected: {disease_data['name']}**")
        st.markdown(f"### Confidence: {confidence*100:.2f}%")
        st.markdown("---")
    
    # Show image and analysis side-by-side
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Leaf Image", width=300)
    
    with col2:
        if class_idx is not None:
            st.subheader("💊 Recommended Medicine")
            st.info(disease_data["medicine"])
            
            st.subheader("🌱 Treatment Advice")
            st.success(disease_data["advice"])
        else:
            st.error("Could not make prediction.")
    
    # Show all class probabilities
    st.markdown("---")
    st.subheader("📊 All Predictions")
    if probs is not None:
        for idx, prob in enumerate(probs[0]):
            class_name = disease_info.get(idx, {}).get("name", f"Class {idx}")
            st.write(f"{class_name}: {prob*100:.2f}%")

