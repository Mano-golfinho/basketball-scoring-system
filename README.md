# Basketball Shot Counter

This project uses a YOLO model to track a basketball and hoop in video, then
counts a made shot when the tracked ball crosses the hoop trigger line.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Preview the default video with the default model:

```powershell
python analyze.py
```

Run without a display window and save an annotated video:

```powershell
python analyze.py --no-display --output runs\annotated.mp4
```

Useful tuning options:

```powershell
python analyze.py --conf 0.35 --line-ratio 0.6 --cooldown 30
```

Class ids are defined in `classes.txt` and `dataset.yaml`:

- `0`: ball
- `1`: hoop

## Dataset

`dataset.yaml` is ready for Ultralytics training:

```powershell
yolo detect train data=dataset.yaml model=yolov8n.pt epochs=100 imgsz=640
```

## Tests

The scoring logic can be tested without OpenCV or Ultralytics:

```powershell
python -m unittest discover
```
