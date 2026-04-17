import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import io
import os

# ======================================================
# UI – Title & Warning
# ======================================================
st.title("Pneumonia Detection from Chest X-Ray")
st.subheader("Deep Learning with PyTorch – Educational Use Only")
st.warning(
    "⚠️ This application is for educational purposes only "
    "and must NOT be used for medical diagnosis."
)

# ======================================================
# Device
# ======================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.write(f"Running on: **{device}**")

# ======================================================
# Classes (MUST match TRAINING EXACTLY)
# Your model was trained with 3 outputs
# ======================================================
classes = [
    "Normal",
    "Bacterial Pneumonia",
    "Viral Pneumonia"
]

# ======================================================
# Image preprocessing (MUST match training)
# ======================================================
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================================================
# Model path (CORRECT WINDOWS PATH)
# ======================================================
MODEL_PATH = r"C:\Jupyter\Pneumonia Classification using PyTorch\model.pth"

# ======================================================
# Safe model loader
# ======================================================
@st.cache_resource
def load_model(model_path):
    if not os.path.exists(model_path):
        st.error(f"❌ Model file not found:\n{model_path}")
        return None

    # ⚠️ Architecture MUST match training
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))  # = 3

    try:
        checkpoint = torch.load(model_path, map_location=device)

        # Case 1: checkpoint has "state_dict"
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])

        # Case 2: checkpoint IS the state_dict
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)

        else:
            raise ValueError("Unsupported checkpoint format")

        model.to(device)
        model.eval()

        # Sanity check
        with torch.no_grad():
            dummy = torch.zeros((1, 3, 224, 224)).to(device)
            out = model(dummy)
            assert out.shape[1] == len(classes)

        st.success("✅ Pneumonia model loaded successfully")
        return model

    except Exception as e:
        st.error("❌ Failed to load the trained model")
        st.error(str(e))
        return None

# ======================================================
# Load model
# ======================================================
model = load_model(MODEL_PATH)

if model is None:
    st.stop()

# ======================================================
# Image uploader
# ======================================================
uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray image (PNG / JPG)",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    try:
        image = Image.open(io.BytesIO(uploaded_file.read())).convert("RGB")
    except Exception:
        st.error("❌ Unable to read the uploaded image.")
        st.stop()

    st.image(image, caption="Uploaded Chest X-Ray", use_column_width=True)

    if st.button("Predict"):
        input_tensor = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probabilities, dim=1)

        st.markdown("## 🔍 Prediction Result")
        st.write(f"**Prediction:** {classes[prediction.item()]}")
        st.write(f"**Confidence:** {confidence.item() * 100:.2f}%")

else:
    st.info("📤 Upload a chest X-ray image to start prediction.")
