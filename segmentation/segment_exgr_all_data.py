import os
import json
import cv2
import numpy as np
from mmdet.apis import init_detector, inference_detector

CONFIG_FILE   = ('work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed_exgr_clean/'
                 'rtmdet_l_convnext_b_4xb32-100e_coco_weed_exgr_clean.py')
CHECKPOINT    = ('work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed_exgr_clean/'
                 'best_coco_bbox_mAP_50_epoch_263.pth')
DEVICE        = 'cpu'         
SCORE_THRESH  = 0.4      

IMG_PATH1  = '/home/jrenato/project_agricultural/data/classification/test/SugarcaneWeeds'
IMG_PATH2  = '/home/jrenato/project_agricultural/data/classification/test/weeds'
MASKS_DIR  = '/home/jrenato/project_agricultural/data/segment/masks'

OUT_DIR        = 'results_segment/exgr'
OUT_DIR_COLOR  = 'results_segment/exgr_color'
METRICS_INDIV  = 'results_segment/metrics_exgr_individual.json'
METRICS_AGG    = 'results_segment/metrics_exgr_aggregated.json'
# ─────────────────────────────────────────────────────────────────────────────


def segment_leaf_with_exgr(roi_bgr: np.ndarray) -> np.ndarray:
    img = roi_bgr.astype(float)
    r, g, b = img[:, :, 2], img[:, :, 1], img[:, :, 0] 

    exg  = 2 * g - r - b
    exgr = exg - (1.4 * r - b)

    exgr_norm = np.zeros_like(exgr)
    mn, mx = np.min(exgr), np.max(exgr)
    if mx > mn:
        exgr_norm = 255.0 * (exgr - mn) / (mx - mn)
    exgr_u8 = exgr_norm.astype(np.uint8)

    blurred = cv2.GaussianBlur(exgr_u8, (5, 5), 0)
    otsu_thresh, _ = cv2.threshold(blurred, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adjusted = max(10, otsu_thresh * 0.85)
    _, binary = cv2.threshold(blurred, adjusted, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        refined = np.zeros_like(binary)
        cv2.drawContours(refined, [largest], 0, 255, -1)
        k2 = np.ones((15, 15), np.uint8)
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, k2)
        return refined
    return binary


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred_bin = (pred > 127).astype(bool)
    gt_bin   = (gt   > 127).astype(bool)

    tp = np.logical_and(pred_bin,  gt_bin).sum()
    fp = np.logical_and(pred_bin, ~gt_bin).sum()
    fn = np.logical_and(~pred_bin, gt_bin).sum()
    tn = np.logical_and(~pred_bin, ~gt_bin).sum()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall    = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    iou       = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    dice      = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    accuracy  = float((tp + tn) / (tp + fp + fn + tn)) if (tp + fp + fn + tn) > 0 else 0.0

    return dict(iou=iou, dice=dice, precision=precision,
                recall=recall, f1=f1, accuracy=accuracy)


def find_image(img_id: str):
    for base in (IMG_PATH1, IMG_PATH2):
        p = os.path.join(base, img_id + '.jpg')
        if os.path.isfile(p):
            return p
    return None


def main():
    os.makedirs(OUT_DIR,       exist_ok=True)
    os.makedirs(OUT_DIR_COLOR, exist_ok=True)
    os.makedirs(os.path.dirname(METRICS_INDIV), exist_ok=True)

    print("Loading detector …")
    model = init_detector(CONFIG_FILE, CHECKPOINT, device=DEVICE)

    mask_files = sorted(f for f in os.listdir(MASKS_DIR) if f.endswith('_mask.png'))
    print(f"Found {len(mask_files)} ground-truth masks.\n")

    individual_results = {}

    for mf in mask_files:
        img_id  = mf.replace('_mask.png', '')
        img_path = find_image(img_id)

        if img_path is None:
            print(f"[SKIP] Image not found for {img_id}")
            continue

        image  = cv2.imread(img_path)
        gt_mask = cv2.imread(os.path.join(MASKS_DIR, mf), cv2.IMREAD_GRAYSCALE)

        if image is None or gt_mask is None:
            print(f"[SKIP] Could not read image or mask for {img_id}")
            continue

        try:
            result = inference_detector(model, img_path)
            pred_instances = result.pred_instances
            bboxes = pred_instances.bboxes.cpu().numpy()
            scores = pred_instances.scores.cpu().numpy()
        except Exception as e:
            print(f"[SKIP] Detection error for {img_id}: {e}")
            continue

        full_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        high_conf = np.where(scores > SCORE_THRESH)[0]

        if len(high_conf) > 0:
            for idx in high_conf:
                box = bboxes[idx].astype(int)
                x1 = max(0, box[0]);  y1 = max(0, box[1])
                x2 = min(image.shape[1], box[2])
                y2 = min(image.shape[0], box[3])
                roi = image[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                roi_mask = segment_leaf_with_exgr(roi)
                full_mask[y1:y2, x1:x2] = np.maximum(
                    full_mask[y1:y2, x1:x2], roi_mask)

        out_mask_path = os.path.join(OUT_DIR, f'{img_id}_pred.png')
        cv2.imwrite(out_mask_path, full_mask)

        overlay = image.copy()
        colored = np.zeros_like(image)
        colored[:, :, 1] = full_mask          # green channel
        cv2.addWeighted(colored, 0.5, overlay, 0.5, 0, overlay)
        cv2.imwrite(os.path.join(OUT_DIR_COLOR, f'{img_id}_overlay.png'), overlay)

        if gt_mask.shape != full_mask.shape:
            gt_mask = cv2.resize(gt_mask, (full_mask.shape[1], full_mask.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)

        metrics = compute_metrics(full_mask, gt_mask)
        individual_results[img_id] = {
            'image_path': img_path,
            'pred_mask':  out_mask_path,
            'n_detections': int(len(high_conf)),
            **metrics
        }
        print(f"[OK] {img_id}  IoU={metrics['iou']:.3f}  F1={metrics['f1']:.3f}  "
              f"Dice={metrics['dice']:.3f}  detections={len(high_conf)}")

    with open(METRICS_INDIV, 'w') as f:
        json.dump(individual_results, f, indent=2)
    print(f"\nIndividual metrics saved → {METRICS_INDIV}")

    if not individual_results:
        print("[ERROR] No images were processed. Check image paths.")
        return

    metric_keys = ['iou', 'dice', 'precision', 'recall', 'f1', 'accuracy']
    agg = {}
    for k in metric_keys:
        vals = [v[k] for v in individual_results.values() if k in v]
        if not vals:
            agg[k] = dict(mean=None, std=None, min=None, max=None, n=0)
            continue
        agg[k] = dict(
            mean=float(np.mean(vals)),
            std=float(np.std(vals)),
            min=float(np.min(vals)),
            max=float(np.max(vals)),
            n=len(vals)
        )
    agg['n_images_processed'] = len(individual_results)

    with open(METRICS_AGG, 'w') as f:
        json.dump(agg, f, indent=2)
    print(f"Aggregated metrics saved → {METRICS_AGG}")

    print("\n── Aggregated Results (ExGR) ──────────────────────────────────")
    for k in metric_keys:
        print(f"  {k:10s}  mean={agg[k]['mean']:.4f}  std={agg[k]['std']:.4f}")


if __name__ == '__main__':
    main()
