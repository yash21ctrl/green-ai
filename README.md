# FloodVision AI — Green AI Capstone Project

**Team Members:** Yashwanth M, Gagan Surya, Shayan Khan  
**GitHub Repository:** https://github.com/yash21ctrl/green-ai

FloodVision AI is a **ResNet34-Unet** semantic segmentation project for pixel-level flood detection from satellite and aerial imagery, deployed as a standalone FastAPI + HTML/CSS/JS web application.

## Mandatory Submission Folder Structure
```text
├── PPT/
│   └── FloodVision_AI_Presentation.pptx
├── IPYNB File/
│   └── FloodVision_AI_Pipeline.ipynb
└── Deployment Code & PDF/
    ├── app.py                                 # Standalone FastAPI server + PyTorch inference
    ├── flood_model.pth                        # Trained ResNet34-Unet weights (~93.4 MB)
    ├── requirements.txt                       # Python dependencies
    ├── README.md                              # Deployment instructions
    ├── FloodVision_AI_Deployment_Guide.pdf    # Complete deployment documentation
    └── static/                                # Standalone HTML/CSS/JS UI + real sample images
```

## Quick Start
```bash
cd "Deployment Code & PDF"
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:8000` in your browser.

## Model & Dataset Scope
- **Architecture:** `ResNet34-Unet` (`256 × 256` RGB input, binary flood mask output with `Sigmoid > 0.50`).
- **Reported Training-Set Metrics:** Mean IoU `0.8421` | Accuracy `84.21%`.
- **Important Note:** The bundled `flood_model.pth` checkpoint works best on imagery matching its training distribution. Out-of-distribution scenes (heavy clouds, dry deserts, dense cities, muddy sediment plumes, or comparison collages) may produce inaccurate masks.
