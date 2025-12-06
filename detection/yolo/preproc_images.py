import cv2
import os

root_dir = './datasets/weed_dataset_aug/'

def perform_clahe_preprocessing(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v_channel = hsv_image[:, :, 2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_v_channel = clahe.apply(v_channel)
    hsv_image[:, :, 2] = clahe_v_channel
    return cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)

#list images in each subfolder
list_images = []
for root, dirs, files in os.walk(root_dir):
    for file in files:
        if file.endswith('.jpg'):
            list_images.append(os.path.join(root, file))

#preprocess images
for img_path in list_images:
    img = cv2.imread(img_path)
    img = perform_clahe_preprocessing(img)
    cv2.imwrite(img_path, img)
    print(f"Preprocessed image: {img_path}")