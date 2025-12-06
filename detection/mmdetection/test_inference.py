from mmdet.apis import DetInferencer
from time import time

model_list = ['work_dirs/dino-5scale_swin-l_8xb2-500e_coco_weed/dino-5scale_swin-l_8xb2-500e_coco_weed.py',
              'work_dirs/retinanet_r101_fpn_ms-640-800-3x_coco_weed/retinanet_r101_fpn_ms-640-800-3x_coco_weed.py',
              'work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed/rtmdet_l_convnext_b_4xb32-100e_coco_weed.py',
              'work_dirs/rtmdet_l_swin_b_p6_4xb16-100e_coco_weed/rtmdet_l_swin_b_p6_4xb16-100e_coco_weed.py',
              'work_dirs/detr_r101_8xb12-500e_coco_weed/detr_r101_8xb12-500e_coco_weed.py']

checkpoint_dir = ['work_dirs/dino-5scale_swin-l_8xb2-500e_coco_weed/epoch_333.pth',
                  'work_dirs/retinanet_r101_fpn_ms-640-800-3x_coco_weed/epoch_500.pth',
                  'work_dirs/rtmdet_l_convnext_b_4xb32-100e_coco_weed/epoch_100.pth',
                  'work_dirs/rtmdet_l_swin_b_p6_4xb16-100e_coco_weed/epoch_100.pth',
                  'work_dirs/detr_r101_8xb12-500e_coco_weed/epoch_197.pth']

model_names = ['dino-swin-l', 'retinanet-r101', 'rtmdet-l-convnext-b', 'rtmdet-l-swin-b-p6', 'detr-r101']

evaluated_index = 3

inferencer = DetInferencer(model=model_list[evaluated_index], weights=checkpoint_dir[evaluated_index], device='cuda:0')

inferencer('../data/classification/test/SugarcaneWeeds/i2820.jpg', 
                     out_dir='inferences/')

time_start = time()
inferencer('../data/classification/test/SugarcaneWeeds/i2820.jpg', 
                     out_dir='inferences/')
time_end = time()

time_in_ms = (time_end-time_start)*1000

print("Model: ", model_names[evaluated_index], " Time: ", time_in_ms, " ms")