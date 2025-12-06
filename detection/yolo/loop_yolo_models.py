from ultralytics import YOLO

models = {
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolo11m": "yolo11m.pt",
    "yolo11l": "yolo11l.pt",
    "yolo11x": "yolo11x.pt",
}

datasets = ["weed.yaml", "weed_aug.yaml"]

for model_name, model_path in models.items():
    for data in datasets:
        tag = data.replace(".yaml", "")      # weed → weed, weed_aug → weed_aug
        run_name = f"{model_name}_{tag}"     # yolo11n_weed, yolo11n_weed_aug, ...
        
        print(f"Training {run_name}...")
        
        model = YOLO(model_path)
        model.train(
            data=data,
            epochs=100,
            imgsz=640,
            project="runs_yolo11",
            name=run_name,
        )

