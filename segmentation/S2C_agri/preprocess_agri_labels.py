# preprocess_agri_labels.py
import numpy as np
import os

# Your defined classes and their mapping to indices
CLASS_MAP = {'sugarcane': 0, 'weed': 1}
NUM_CLASSES = 2

def create_npy_label_file(txt_label_file, output_npy_file):
    label_dict = {}
    with open(txt_label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            
            img_filename_with_ext = parts[0] # e.g., "img1.jpg"
            img_basename = os.path.splitext(img_filename_with_ext)[0] # e.g., "img1"
            
            class_indices = [int(x) for x in parts[1:]]
            
            label_vector = np.zeros(NUM_CLASSES, dtype=np.float32)
            for idx in class_indices:
                if 0 <= idx < NUM_CLASSES:
                    label_vector[idx] = 1.0
            label_dict[img_basename] = label_vector
            
    np.save(output_npy_file, label_dict)
    print(f"Saved processed labels to: {output_npy_file}")

if __name__ == '__main__':
    # Ensure agri_train.txt and agri_val.txt are already generated
    # from the previous step (Phase 2, Step 4 of the prior checklist)
    create_npy_label_file('agri_train.txt', 'agri_cls_labels_train.npy')
    create_npy_label_file('agri_val.txt', 'agri_cls_labels_val.npy')