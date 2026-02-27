SRC_LIST="./data/segment/masks"

SRC_EPOCH="./S2C/qualitative_results/250530_s2c_agri_s2c_final_run/epoch_39"

DST_BIN="./results_segment/weakly"
DST_COL="./results_segment/weakly_color"

for f in "$SRC_LIST"/i*_mask.png; do
    base=$(basename "$f" _mask.png)

    bin_src="$SRC_EPOCH/segmentation_masks_weed_binary/${base}_weed_binary_mask.png"
    col_src="$SRC_EPOCH/segmentation_overlays_weed/${base}_weed_overlay.jpg"

    if [ -f "$bin_src" ]; then
        cp "$bin_src" "$DST_BIN/${base}_pred.png"
    else
        echo "Missing binary mask for $base"
    fi

    if [ -f "$col_src" ]; then
        cp "$col_src" "$DST_COL/${base}_overlay.png"
    else
        echo "Missing overlay for $base"
    fi
done