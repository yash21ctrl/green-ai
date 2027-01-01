# FloodVision AI — Green AI Capstone Project

**Team Members:** Yashwanth M, Gagan Surya, Shayan Khan  
**GitHub Repository:** https://github.com/yash21ctrl/green-ai

FloodVision AI is a **ResNet34-Unet** semantic segmentation project for pixel-level flood detection from aerial and satellite imagery, retrained on the real **FloodNet** benchmark dataset (`2,343` labeled images) and deployed as a standalone FastAPI + HTML/CSS/JS web application.

## Mandatory Submission Folder Structure
```text
├── PPT/
│   └── FloodVision_AI_Presentation.pptx
├── IPYNB File/
│   └── FloodVision_AI_Pipeline.ipynb
└── Deployment Code & PDF/
    ├── app.py                                 # Standalone FastAPI server + PyTorch inference
    ├── flood_model.pth                        # FloodNet-trained ResNet34-Unet weights (~93.4 MB)
    ├── requirements.txt                       # Python dependencies
    ├── README.md                              # Deployment instructions
    ├── FloodVision_AI_Deployment_Guide.pdf    # Complete deployment documentation
    └── static/                                # Standalone HTML/CSS/JS UI + FloodNet test samples
```

## Quick Start
```bash
cd "Deployment Code & PDF"
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:8000` in your browser.

## Held-Out Test Benchmark (FloodNet, 448 Unseen Images)
| Metric | Original Model (`th=0.50`) | Upgraded Model (`th=0.55`) | Improvement |
|---|---:|---:|---:|
| **IoU** | `0.1210` | **`0.7066`** | **+0.5857 (5.8×)** |
| **Dice / F1** | `0.2159` | **`0.8281`** | **+0.6122** |
| **Precision** | `0.2099` | **`0.8149`** | **+0.6050** |
| **Recall** | `0.2221` | **`0.8417`** | **+0.6196** |
| **Pixel Accuracy** | `76.51%` | **`94.91%`** | **+18.40 pts** |

*Out-of-distribution note:* False positives dropped sharply on dry urban (`10.8%` → `0.0%`) and dry desert (`4.6%` → `0.3%`) scenes. Muddy inland floodwater and heavy white clouds in unseen satellite domains can still cause errors without SAR radar or broader multi-dataset fine-tuning.
