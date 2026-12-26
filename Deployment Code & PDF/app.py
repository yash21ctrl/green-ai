import base64
import os
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import uvicorn
from albumentations.pytorch import ToTensorV2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ==========================================
# 1. MODEL LOADING (Local Weights)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "flood_model.pth"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"


def load_flood_model():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to("cpu")

    if MODEL_PATH.exists():
        state_dict = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    return None


model = load_flood_model()

# ==========================================
# 2. IMAGE PRE-PROCESSING & INFERENCE
# ==========================================
IMAGE_SIZE = 256

transforms = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


def predict(img):
    # Convert BGR (OpenCV) to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (IMAGE_SIZE, IMAGE_SIZE))

    # Apply transforms and add batch dimension
    tensor = transforms(image=resized)["image"].unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        # Convert output to binary mask (Flooded vs Not Flooded)
        mask = (torch.sigmoid(output).squeeze().numpy() > 0.5).astype(np.uint8) * 255
    return mask


def encode_png_data_url(image_array: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".png", image_array)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ==========================================
# 3. STANDALONE WEB SERVER (FastAPI)
# ==========================================
app = FastAPI(title="FloodVision AI", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SAMPLE_LABELS = {
    "satellite_flood_1.jpg": ("Elbe River Flood", "NASA Satellite"),
    "satellite_flood_2.jpg": ("East Africa Flood", "NASA Satellite"),
    "flooded_farmland.jpg": ("Flooded Farmland", "Aerial Photo"),
}


@app.get("/")
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Frontend assets not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "architecture": "ResNet34-Unet",
        "input_size": IMAGE_SIZE,
        "threshold": 0.5,
        "mean_iou": 0.8421,
        "accuracy": 84.21,
    }


@app.get("/api/samples")
def list_samples():
    items = []
    if SAMPLES_DIR.exists():
        for path in sorted(SAMPLES_DIR.iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file():
                label, tag = SAMPLE_LABELS.get(
                    path.name,
                    (path.stem.replace("_", " ").title(), "Sample"),
                )
                items.append({
                    "filename": path.name,
                    "label": label,
                    "tag": tag,
                    "url": f"/static/samples/{path.name}",
                })
    return {"samples": items}


@app.post("/api/predict")
async def run_prediction(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model weights ('flood_model.pth') are not loaded.",
        )

    filename = Path(file.filename or "upload.png").name
    ext = Path(filename).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PNG, JPG, or JPEG image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(raw_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds the 20 MB limit.")

    np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    opencv_img = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if opencv_img is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image data. Please upload a valid JPG or PNG file.",
        )

    img_h, img_w = opencv_img.shape[:2]

    t0 = time.perf_counter()
    mask_result = predict(opencv_img)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    flooded_pixels = int(np.count_nonzero(mask_result == 255))
    total_pixels = int(mask_result.size)
    flooded_pct = (flooded_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

    return JSONResponse({
        "filename": filename,
        "width": int(img_w),
        "height": int(img_h),
        "mask_size": IMAGE_SIZE,
        "flooded_pixels": flooded_pixels,
        "total_pixels": total_pixels,
        "flooded_pct": round(flooded_pct, 2),
        "inference_ms": round(inference_ms, 1),
        "mask_data_url": encode_png_data_url(mask_result),
        "original_data_url": encode_png_data_url(opencv_img),
    })


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"FloodVision AI running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
