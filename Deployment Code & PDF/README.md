# FloodVision AI

FloodVision AI is a standalone web application for pixel-level flood segmentation from satellite and aerial imagery. It uses a **ResNet34-Unet** semantic segmentation model (`flood_model.pth`) served through a lightweight FastAPI backend with a custom standalone web frontend.

## Key Features
- **Semantic Segmentation**: ResNet34 encoder with U-Net decoder generating a `256 × 256` binary flood mask (`Sigmoid > 0.5`).
- **Standalone Web Interface**: FastAPI + vanilla HTML/CSS/JS frontend with zero Streamlit dependency.
- **Interactive Inspection**: Switch between **Side-by-Side**, **Split Compare**, and **Cyan Overlay** views with adjustable overlay opacity and PNG export.
- **Real Sample Imagery**: Built-in public-domain aerial flood samples for one-click verification.

## Tech Stack
- **Model & Inference**: PyTorch, Segmentation Models PyTorch (SMP), OpenCV, Albumentations, NumPy
- **Backend**: FastAPI, Uvicorn
- **Frontend**: HTML5, CSS3, JavaScript (ES6)

## Project Structure
```text
├── app.py              # Standalone FastAPI server and PyTorch inference pipeline
├── flood_model.pth     # Trained ResNet34-Unet weights
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── static/
    ├── index.html      # Standalone dashboard markup
    ├── styles.css      # Navy, cyan, and neutral design system
    ├── app.js          # Upload, inference, comparison slider, overlay, and exports
    └── samples/        # Sample aerial flood images
```

## Setup & Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the standalone app:
   ```bash
   python app.py
   ```
3. Open `http://127.0.0.1:8000` in your browser.
