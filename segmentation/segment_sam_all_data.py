import os
import json
import cv2
import numpy as np
from mmdet.apis import init_detector, inference_detector
from ultralytics import SAM

CONFIG_FILE   = ('work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed_exgr_clean/'
                 'rtmdet_l_convnext_b_4xb32-100e_coco_weed_exgr_clean.py')
CHECKPOINT    = ('work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed_exgr_clean/'
                 'best_coco_bbox_mAP_50_epoch_263.pth')
SAM_WEIGHTS   = 'sam_b.pt'
DEVICE        = 'cpu'          
SCORE_THRESH  = 0.4            

IMG_PATH1  = '../data/classification/test/SugarcaneWeeds'
IMG_PATH2  = '../data/classification/test/weeds'
MASKS_DIR  = '../data/segment/masks'

OUT_DIR        = 'results_segment/sam'
OUT_DIR_COLOR  = 'results_segment/sam_color'
METRICS_INDIV  = 'results_segment/metrics_sam_individual.json'
METRICS_AGG    = 'results_segment/metrics_sam_aggregated.json'
# ─────────────────────────────────────────────────────────────────────────────


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred_bin = (pred > 127).astype(bool)
    gt_bin   = (gt   > 127).astype(bool)

    tp = np.logical_and( pred_bin,  gt_bin).sum()
    fp = np.logical_and( pred_bin, ~gt_bin).sum()
    fn = np.logical_and(~pred_bin,  gt_bin).sum()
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
    print("Loading SAM …")
    sam_model = SAM(SAM_WEIGHTS)

    mask_files = sorted(f for f in os.listdir(MASKS_DIR) if f.endswith('_mask.png'))
    print(f"Found {len(mask_files)} ground-truth masks.\n")

    individual_results = {}

    for mf in mask_files:
        img_id   = mf.replace('_mask.png', '')
        img_path = find_image(img_id)

        if img_path is None:
            print(f"[SKIP] Image not found for {img_id}")
            continue

        image   = cv2.imread(img_path)
        gt_mask = cv2.imread(os.path.join(MASKS_DIR, mf), cv2.IMREAD_GRAYSCALE)

        if image is None or gt_mask is None:
            print(f"[SKIP] Could not read image or mask for {img_id}")
            continue

        h, w = image.shape[:2]

        try:
            result = inference_detector(model, img_path)
            pred_instances = result.pred_instances
            bboxes = pred_instances.bboxes.cpu().numpy()
            scores = pred_instances.scores.cpu().numpy()
        except Exception as e:
            print(f"[SKIP] Detection error for {img_id}: {e}")
            continue

        full_mask = np.zeros((h, w), dtype=np.uint8)
        high_conf = np.where(scores > SCORE_THRESH)[0]

        if len(high_conf) > 0:
            for idx in high_conf:
                box = bboxes[idx].astype(int)
                x1 = max(0, box[0]);  y1 = max(0, box[1])
                x2 = min(w, box[2]);  y2 = min(h, box[3])

                try:
                    sam_results = sam_model(img_path, bboxes=[x1, y1, x2, y2])
                except Exception as e:
                    print(f"  [WARN] SAM error on {img_id} box {idx}: {e}")
                    continue

                if (not sam_results
                        or sam_results[0].masks is None
                        or len(sam_results[0].masks.data) == 0):
                    continue

                sam_mask = sam_results[0].masks.data[0].cpu().numpy()

                if sam_mask.shape[:2] != (h, w):
                    sam_mask = cv2.resize(sam_mask.astype(np.float32), (w, h),
                                         interpolation=cv2.INTER_NEAREST)

                binary = np.where(sam_mask > 0.5, 255, 0).astype(np.uint8)
                full_mask = np.maximum(full_mask, binary)

        out_mask_path = os.path.join(OUT_DIR, f'{img_id}_pred.png')
        cv2.imwrite(out_mask_path, full_mask)

        overlay = image.copy()
        colored = np.zeros_like(image)
        colored[:, :, 1] = full_mask         
        cv2.addWeighted(colored, 0.5, overlay, 0.5, 0, overlay)
        cv2.imwrite(os.path.join(OUT_DIR_COLOR, f'{img_id}_overlay.png'), overlay)

        if gt_mask.shape != full_mask.shape:
            gt_mask = cv2.resize(gt_mask, (w, h),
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

    print("\n── Aggregated Results (SAM) ───────────────────────────────────")
    for k in metric_keys:
        print(f"  {k:10s}  mean={agg[k]['mean']:.4f}  std={agg[k]['std']:.4f}")


if __name__ == '__main__':
    main()
