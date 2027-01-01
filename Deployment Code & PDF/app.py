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
# 1. MODEL LOADING (Local FloodNet Weights)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "flood_model.pth"
STATIC_DIR = BASE_DIR / "static"
SAMPLES_DIR = STATIC_DIR / "samples"

INPUT_W = 256
INPUT_H = 192
THRESHOLD = 0.55  # Tuned on held-out FloodNet val split (450 images)

MODEL_METRICS = {
    "mean_iou": 0.7066,
    "dice": 0.8281,
    "precision": 0.8149,
    "recall": 0.8417,
    "accuracy": 94.91,
    "dataset": "FloodNet (2,343 images)",
    "test_images": 448,
}


def load_flood_model():
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to("cpu")

    if MODEL_PATH.exists():
        state_dict = torch.load(str(MODEL_PATH), map_location="cpu", weights_only=False)
        state_dict = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in state_dict.items()
        }
        model.load_state_dict(state_dict)
        model.eval()
        return model

    return None


model = load_flood_model()

# ==========================================
# 2. IMAGE PRE-PROCESSING & INFERENCE
# ==========================================
transforms = A.Compose([
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])


def predict(img):
    # Convert BGR (OpenCV) to RGB and resize to native 4:3 FloodNet training resolution
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)

    tensor = transforms(image=resized)["image"].unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.sigmoid(output).squeeze().numpy()
        mask = (probs > THRESHOLD).astype(np.uint8) * 255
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
app = FastAPI(title="FloodVision AI", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SAMPLE_LABELS = {
    "floodnet_residential.jpg": ("Residential Flood Zone", "FloodNet Test"),
    "floodnet_river.jpg": ("Riverbank Channel", "FloodNet Test"),
    "floodnet_suburban.jpg": ("Suburban Edge Flood", "FloodNet Test"),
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
        "input_width": INPUT_W,
        "input_height": INPUT_H,
        "threshold": THRESHOLD,
        **MODEL_METRICS,
    }


@app.get("/api/samples")
def list_samples():
    items = []
    if SAMPLES_DIR.exists():
        for path in sorted(SAMPLES_DIR.iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path.is_file():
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
    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PNG, JPG, JPEG, or WEBP image.",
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
            detail="Could not decode image data. Please upload a valid PNG, JPG, JPEG, or WEBP file.",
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
        "mask_width": INPUT_W,
        "mask_height": INPUT_H,
        "threshold": THRESHOLD,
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
    print(f"FloodVision AI v2 running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
