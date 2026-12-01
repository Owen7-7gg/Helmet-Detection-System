
# Motorcycle Helmet Detection - Streamlit starter

## 1. Project structure

```text
Motorcycle_Helmet_Detection/
├── app.py
├── requirements.txt
├── models/
│   ├── yolov8n.pt
│   └── best_helmet_cnn.keras
└── evidence/
```

Copy your existing `yolov8n.pt` and `best_helmet_cnn.keras` files from Colab into `models/`.

## 2. Create a virtual environment (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a TensorFlow version compatible with your Python version if pip reports a TensorFlow installation error. Python 3.10 or 3.11 is a practical starting point; check the current TensorFlow compatibility table.

## 3. Run

```powershell
streamlit run app.py
```

Streamlit will print a local URL, normally http://localhost:8501.

## 4. How this starter behaves

- Uploads an MP4/MOV/AVI/MKV video.
- Uses the notebook's YOLO person tracking + ByteTrack flow.
- Uses the existing Keras CNN on the upper 35% of each person box.
- Preserves the notebook's CNN preprocessing assumption: the model includes Rescaling(1./255), so the app does not divide pixels by 255 again.
- Preserves 9 prediction history slots, 5-vote decision threshold, 0.65 confidence threshold, 120-pixel minimum person height, and one evidence image per track ID.
- Offers horizontal and vertical dashboard layouts.

## 5. Important notes

This is frame-by-frame playback of an uploaded video. It is not a live camera/CCTV input. "Original video speed" attempts to pace playback at the video's FPS, but model inference may be slower.

The code assumes the CNN output class order is:
`["With Helmet", "Without Helmet"]`.

Before a project demonstration, test with multiple videos and verify the class order, image preprocessing, and evidence snapshots. The one-snapshot-per-track behavior is retained from the notebook; a tracker ID can occasionally be reused or assigned incorrectly in crowded scenes.
