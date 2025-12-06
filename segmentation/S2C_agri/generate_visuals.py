# generate_visuals.py
from __future__ import division
from __future__ import print_function

import os
import os.path as osp
from tqdm import tqdm
import importlib
import argparse
import logging
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw # Added ImageDraw for overlay
import matplotlib.pyplot as plt 

# Custom
import tools.utils as utils
from tools.imutils import voc_palette # Not used directly here, but good to have if needed
from tools.imutils import denorm # Assuming denorm is in imutils for original image recovery

# Define your agricultural categories and number of classes
AGRI_CATEGORIES = ['sugarcane', 'weed'] # Class 0: sugarcane, Class 1: weed
WEED_CLASS_INDEX = 1 # Based on AGRI_CATEGORIES
NUM_AGRI_CLASSES = 2

# Palette for multi-class mask: 0: background (black), 1: sugarcane (green), 2: weed (red)
MULTI_CLASS_VIS_PALETTE = [0,0,0,  0,255,0,  255,0,0] + [0]*(253*3)

# For weed-only binary mask: 0: background (black), 255: weed (white)
WEED_BINARY_PALETTE = [0,0,0, 255,255,255] + [0]*(254*3) # Simple B&W

def get_args():
    parser = argparse.ArgumentParser()
    # --- Essential Arguments ---
    parser.add_argument("--name", required=True, type=str, help="Experiment name")
    parser.add_argument("--epoch", required=True, type=int, help="Model epoch to load")
    parser.add_argument("--model_arch", default='s2c', type=str, help="Model architecture")
    parser.add_argument("--infer_list", default="agri_val.txt", type=str, help="Image list for inference")
    parser.add_argument("--output_base_dir", default="./visual_outputs", type=str, help="Base output directory")

    # --- Dataset Related Arguments ---
    parser.add_argument("--flat_image_dir", default='./data/all_unique_agri_images_jpg/', type=str, help="Path to flat image directory")
    parser.add_argument("--npy_label_file_val", default='agri_cls_labels_val.npy', type=str, help="Path to .npy validation labels")
    parser.add_argument("--use_se", action='store_true', help="Use SE maps")
    parser.add_argument("--se_path", default='./se_maps_agri/', type=str, help="Path to SE maps")
    parser.add_argument("--resize", default=[256, 512], nargs='+', type=float, help="Resize range")
    parser.add_argument("--crop", default=256, type=int, help="Crop size")

    # --- Model Architecture Arguments ---
    parser.add_argument("--C", default=NUM_AGRI_CLASSES, type=int, help="Number of classes")
    parser.add_argument("--D", default=256, type=int, help="Feature dimension")
    parser.add_argument("--sstart", default=2, type=int, help="CPM start epoch")

    # --- Inference Control ---
    parser.add_argument("--batch_size", default=1, type=int, help="Batch size for inference")
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--cam_bg_threshold", default=0.9, type=float, help="Background threshold for multi-class CAM argmax")
    parser.add_argument("--weed_fg_threshold", default=0.9, type=float, help="Foreground threshold for binary weed mask from its CAM") # NEW
    parser.add_argument("--overlay_opacity", default=0.4, type=float, help="Opacity for weed overlay (0.0 to 1.0)") # NEW


    parser.add_argument("--debug", action='store_true', help="Debug flag")
    args = parser.parse_args()
    return args

if __name__ == '__main__':
    args = get_args()
    args.categories = AGRI_CATEGORIES

    # --- 1. Setup Paths ---
    exp_name_trained = args.name
    ckpt_path = osp.join('./experiments', exp_name_trained, 'ckpt')
    
    output_dir_for_this_run = osp.join(args.output_base_dir, exp_name_trained, f"epoch_{args.epoch}")
    # Directories for outputs from model.infer_multi
    cam_overlays_path = osp.join(output_dir_for_this_run, 'cam_overlays_model_default') # Renamed for clarity
    cam_dicts_path = osp.join(output_dir_for_this_run, 'cam_dicts')
    # Directories for our custom visualizations
    multi_class_seg_masks_path = osp.join(output_dir_for_this_run, 'segmentation_masks_multiclass')
    weed_binary_masks_path = osp.join(output_dir_for_this_run, 'segmentation_masks_weed_binary') # NEW
    weed_overlays_path = osp.join(output_dir_for_this_run, 'segmentation_overlays_weed') # NEW
    
    os.makedirs(cam_overlays_path, exist_ok=True)
    os.makedirs(cam_dicts_path, exist_ok=True)
    os.makedirs(multi_class_seg_masks_path, exist_ok=True)
    os.makedirs(weed_binary_masks_path, exist_ok=True) # NEW
    os.makedirs(weed_overlays_path, exist_ok=True) # NEW

    log_file = osp.join(output_dir_for_this_run, 'generation_log.txt')
    if osp.exists(log_file): os.remove(log_file)
    logging.basicConfig(filename=log_file, level=logging.INFO, 
                        format='%(asctime)s %(levelname)s: %(message)s')
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    logging.getLogger('').addHandler(console_handler)

    logging.info("Starting Visual Generation with Args:")
    for arg_name, val in vars(args).items():
        logging.info(f"  {arg_name}: {val}")

    # --- 2. Load Model ---
    model_args_namespace = argparse.Namespace(**vars(args))
    if not hasattr(model_args_namespace, 'T'): model_args_namespace.T = 1.0
    if not hasattr(model_args_namespace, 'th_multi'): model_args_namespace.th_multi = 0.5
    if not hasattr(model_args_namespace, 'W'): model_args_namespace.W = [1.0, 1.0, 1.0]

    model_module_name = f'models.model_{args.model_arch}'
    model_class_name = 'model_WSSS'
    
    try:
        model_module = importlib.import_module(model_module_name)
        model_class = getattr(model_module, model_class_name)
        model = model_class(model_args_namespace, logger=logging, writer=None)
    except Exception as e:
        logging.error(f"Error loading model class {model_class_name} from {model_module_name}: {e}", exc_info=True)
        exit()

    logging.info(f"Loading model checkpoint from epoch {args.epoch} in {ckpt_path}")
    try:
        model.load_model(args.epoch, ckpt_path)
    except Exception as e:
        logging.error(f"Error loading model weights: {e}. Ensure epoch number and path are correct.", exc_info=True)
        exit()

    model.set_phase('eval')
    model.infer_init()

    # --- 3. Create DataLoader ---
    try:
        dataset_args = args 
        infer_dataset = utils.build_dataset_sam(dataset_args, phase='val', 
                                                path=args.infer_list, 
                                                use_se=args.use_se, 
                                                se_path=args.se_path)
        infer_data_loader = DataLoader(infer_dataset, batch_size=args.batch_size, shuffle=False, 
                                     pin_memory=False, drop_last=False, num_workers=args.num_workers)
    except Exception as e:
        logging.error(f"Error creating DataLoader: {e}", exc_info=True)
        exit()
    
    logging.info(f"Loaded dataset from {args.infer_list} with {len(infer_dataset)} images.")

    # --- 4. Inference Loop ---
    for iter_idx, pack in enumerate(tqdm(infer_data_loader, desc="Generating Visuals")):
        try:
            model.unpack(pack)
            model.infer_multi(f"eval_e{args.epoch}", 
                              cam_overlays_path, # Model's default CAM overlays
                              cam_dicts_path, 
                              None, vis=True, dict=True, crf=False, writer=None) 
            
            current_image_name = model.name # e.g., "i1255"
            original_image_path = osp.join(args.flat_image_dir, current_image_name + '.jpg')
            if not osp.exists(original_image_path):
                logging.warning(f"Original image not found for {current_image_name} at {original_image_path}. Skipping.")
                continue
            original_img_pil = Image.open(original_image_path).convert("RGB")

            cam_dict_file = osp.join(cam_dicts_path, current_image_name + '.npy')
            if not osp.exists(cam_dict_file):
                logging.warning(f"CAM dictionary not found for {current_image_name}. Skipping.")
                continue
            
            cam_dict_loaded = np.load(cam_dict_file, allow_pickle=True).item()
            if not cam_dict_loaded:
                logging.warning(f"Empty CAM dictionary for {current_image_name}. Skipping.")
                continue

            h, w = next(iter(cam_dict_loaded.values())).shape 

            # --- Multi-class Segmentation Mask (as before) ---
            num_output_channels_for_argmax = NUM_AGRI_CLASSES + 1
            cam_tensor_for_argmax = np.zeros((num_output_channels_for_argmax, h, w), dtype=np.float32)
            if 0 in cam_dict_loaded: cam_tensor_for_argmax[1] = cam_dict_loaded[0] # Sugarcane
            if WEED_CLASS_INDEX in cam_dict_loaded: cam_tensor_for_argmax[2] = cam_dict_loaded[WEED_CLASS_INDEX] # Weed
            cam_tensor_for_argmax[0, :, :] = args.cam_bg_threshold 
            pred_segmentation_mask = np.argmax(cam_tensor_for_argmax, axis=0).astype(np.uint8)
            
            mask_img_multiclass = Image.fromarray(pred_segmentation_mask, mode='P')
            mask_img_multiclass.putpalette(MULTI_CLASS_VIS_PALETTE)
            mask_img_multiclass.save(osp.join(multi_class_seg_masks_path, current_image_name + '_multiclass_segmask.png'))

            # --- Weed-Only Binary Segmentation Mask ---
            if WEED_CLASS_INDEX in cam_dict_loaded:
                weed_cam = cam_dict_loaded[WEED_CLASS_INDEX] # Normalized CAM for weed
                weed_binary_mask_np = (weed_cam > args.weed_fg_threshold).astype(np.uint8) * 255 # 0 or 255
                
                weed_binary_mask_img = Image.fromarray(weed_binary_mask_np, mode='L') # Grayscale
                # Optional: save with a B&W palette if preferred for direct viewing as P mode
                # weed_binary_mask_img.putpalette(WEED_BINARY_PALETTE) 
                weed_binary_mask_img.save(osp.join(weed_binary_masks_path, current_image_name + '_weed_binary_mask.png'))

                # --- Weed-Only Overlay (Green on Original) ---
                # Resize original image to match CAM dimensions if they differ (CAMs are on H,W of model's feature map)
                original_img_resized_for_overlay = original_img_pil.resize((w, h), Image.LANCZOS)
                
                # Create a green color mask for weed areas
                # Start with a transparent RGBA image
                green_overlay = Image.new("RGBA", original_img_resized_for_overlay.size, (0,0,0,0))
                draw = ImageDraw.Draw(green_overlay)
                
                # Get weed pixels from the binary mask (where value is 255)
                weed_pixels_mask = (weed_binary_mask_np == 255)
                
                # Define green color with desired opacity
                green_color_tuple = (0, 255, 0, int(255 * args.overlay_opacity)) # R, G, B, Alpha
                
                # For Pillow < ~9.0.0, can't directly use numpy bool mask in ImageDraw.
                # A simple way is to iterate or create a colored image and mask it.
                # Let's create a solid green image and use the mask as an alpha channel.
                solid_green_for_weed = Image.new("RGBA", original_img_resized_for_overlay.size, green_color_tuple)
                # Use the binary weed mask (0 or 255) as the alpha mask for the green color.
                # Ensure weed_binary_mask_img is 'L' mode for this.
                alpha_mask_for_green = Image.fromarray(weed_binary_mask_np, mode='L')

                # Composite the green overlay onto a copy of the original image
                # Convert original to RGBA to allow alpha compositing
                img_for_overlay_rgba = original_img_resized_for_overlay.convert("RGBA")
                img_with_weed_overlay = Image.alpha_composite(img_for_overlay_rgba, Image.composite(solid_green_for_weed, Image.new("RGBA", original_img_resized_for_overlay.size, (0,0,0,0)), alpha_mask_for_green))
                
                img_with_weed_overlay.convert("RGB").save(osp.join(weed_overlays_path, current_image_name + '_weed_overlay.jpg'))

            else:
                logging.warning(f"Weed CAM (index {WEED_CLASS_INDEX}) not found in cam_dict for {current_image_name}.")

        except Exception as e:
            current_image_name_str = model.name if hasattr(model, 'name') and model.name else f"iter_{iter_idx}"
            logging.error(f"Error processing {current_image_name_str}: {e}", exc_info=True)

    logging.info(f"Visualizations saved in {output_dir_for_this_run}")