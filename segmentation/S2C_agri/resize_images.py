# scripts/resize_images.py
import os
from PIL import Image
import glob

# --- Configuration ---
SOURCE_IMAGE_BASE_DIR = './data/' # Where your original 'train' and 'val' folders are
DEST_IMAGE_BASE_DIR = './data_resized/' # New location for resized images
TARGET_LONGEST_SIDE = 1024
# --- End Configuration ---

def resize_image_aspect_ratio(image_path, output_path, longest_side):
    try:
        img = Image.open(image_path).convert("RGB")
        original_width, original_height = img.size

        if original_width > longest_side or original_height > longest_side:
            if original_width > original_height:
                new_width = longest_side
                new_height = int(original_height * (longest_side / original_width))
            else:
                new_height = longest_side
                new_width = int(original_width * (longest_side / original_height))
            
            img = img.resize((new_width, new_height), Image.LANCZOS) # Or Image.ANTIALIAS
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        img.save(output_path, "JPEG", quality=90) # Save as JPEG
        # print(f"Resized and saved: {output_path}")
    except Exception as e:
        print(f"Error resizing {image_path}: {e}")

def process_images():
    subfolders_to_process = []
    for split in ['train', 'val']: # Add 'test' if you have it
        split_path = os.path.join(SOURCE_IMAGE_BASE_DIR, split)
        if os.path.exists(split_path):
            for category_folder in os.listdir(split_path):
                category_path = os.path.join(split_path, category_folder)
                if os.path.isdir(category_path):
                    subfolders_to_process.append(category_path)
    
    total_files = 0
    for folder in subfolders_to_process:
        image_files = glob.glob(os.path.join(folder, '*.jpg')) + \
                      glob.glob(os.path.join(folder, '*.jpeg')) + \
                      glob.glob(os.path.join(folder, '*.png'))
        total_files += len(image_files)
    
    processed_files = 0
    print(f"Found {total_files} images to process.")

    for source_folder_path in subfolders_to_process:
        relative_path = os.path.relpath(source_folder_path, SOURCE_IMAGE_BASE_DIR)
        dest_folder_path = os.path.join(DEST_IMAGE_BASE_DIR, relative_path)

        image_files = glob.glob(os.path.join(source_folder_path, '*.jpg')) + \
                      glob.glob(os.path.join(source_folder_path, '*.jpeg')) + \
                      glob.glob(os.path.join(source_folder_path, '*.png'))

        for source_img_path in image_files:
            filename = os.path.basename(source_img_path)
            # Ensure output is JPEG for consistency
            dest_filename = os.path.splitext(filename)[0] + '.jpg'
            dest_img_path = os.path.join(dest_folder_path, dest_filename)
            
            resize_image_aspect_ratio(source_img_path, dest_img_path, TARGET_LONGEST_SIDE)
            processed_files += 1
            if processed_files % 100 == 0 or processed_files == total_files:
                print(f"Processed {processed_files}/{total_files} images...")

    print(f"Finished resizing {processed_files} images into {DEST_IMAGE_BASE_DIR}")

if __name__ == '__main__':
    if not os.path.exists(SOURCE_IMAGE_BASE_DIR):
        print(f"Error: Source image directory '{SOURCE_IMAGE_BASE_DIR}' not found. Please adjust.")
    else:
        process_images()