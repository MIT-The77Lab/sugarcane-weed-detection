import os

class_map = {'sugarcane': 0, 'weed': 1}
# Base directory for your TRAIN/VAL split image categories
base_image_folders_dir = './data/' # UPDATED PATH

def generate_label_file(split_name, output_filename):
    lines = []
    # Path to the specific split (e.g., ./data/train/ or ./data/val/)
    split_path_root = os.path.join(base_image_folders_dir, split_name)

    for class_folder_name in os.listdir(split_path_root):
        # Path to category folder (e.g., ./data/train/sugarcane/)
        class_folder_path = os.path.join(split_path_root, class_folder_name)
        if not os.path.isdir(class_folder_path): continue

        current_labels = []
        # Check for 'sugarcane' and 'weed' in the folder name
        if 'sugarcane' in class_folder_name.lower():
            current_labels.append(str(class_map['sugarcane']))
        if 'weed' in class_folder_name.lower(): # Catches 'weed' and 'SugarcaneWeeds'
            current_labels.append(str(class_map['weed']))

        if not current_labels: continue # Skip if folder name doesn't match

        for img_file in os.listdir(class_folder_path):
            if img_file.lower().endswith('.jpg'): # Assuming JPG images
                # Use only unique labels and sort them for consistency
                unique_sorted_labels = sorted(list(set(current_labels)))
                lines.append(f"{img_file} {' '.join(unique_sorted_labels)}")

    with open(output_filename, 'w') as f:
        for line in sorted(lines): # Sort lines for consistent file output
            f.write(line + '\n')
    print(f"Generated {output_filename}")

generate_label_file('train', 'agri_train.txt')
generate_label_file('val', 'agri_val.txt')