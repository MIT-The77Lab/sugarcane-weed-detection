import os, time
import os.path as osp
import argparse
import glob
import random
import pdb

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import itertools

# Image tools
import cv2
import PIL
from PIL import Image
from matplotlib import pyplot as plt
import matplotlib
matplotlib.use('Agg') 
from torchvision import transforms

import voc12.data
from tools import utils, pyutils
from tools.imutils import save_img, denorm, _crf_with_alpha, cam_on_image, voc_palette

from scipy import ndimage as ndi
from skimage.feature import peak_local_max

# import resnet38d
from networks import resnet38d
import torch_scatter

# import SAM
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from segment_anything.predictor import SamPredictor
from segment_anything.utils.transforms import ResizeLongestSide

def set_grad(nets, requires_grad=False):
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad

class model_WSSS():

    def __init__(self, args, logger=None, writer=None):

        self.args = args
        # self.categories = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
        #                    'bus', 'car', 'cat', 'chair', 'cow',
        #                    'diningtable', 'dog', 'horse', 'motorbike', 'person',
        #                    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
        
        self.categories = ['sugarcane', 'weed'] # CHANGED

        # Common things
        self.phase = 'train'
        self.dev = 'cuda'
        self.bce = nn.BCEWithLogitsLoss()
        self.L1 = nn.L1Loss()
        self.bs = args.batch_size
        if logger is not None:
            self.logger = logger
        if writer is not None:
            self.writer = writer

        # Attributes
        self.C = 2 #args.C  # Number of classes - VOC : 20
        self.D = args.D  # Feature dimension - Default : 256
        self.W = args.W  # Weight for each term in loss - Default : [1, 1, 1]

        self.T = args.T
        self.th_multi = args.th_multi # Default: 0.5
        self.size_sam = 1024

        # Model attributes
        self.net_names = ['net_main']
        self.base_names = ['cls', 'ssc', 'cpm']
        self.loss_names = ['loss_' + bn for bn in self.base_names]
        self.acc_names = ['acc_' + bn for bn in self.base_names]

        self.nets = []
        self.opts = []

        # Evaluation-related
        self.running_loss = [0] * len(self.loss_names)
        self.right_count = [0] * len(self.acc_names)
        self.wrong_count = [0] * len(self.acc_names)
        self.accs = [0] * len(self.acc_names)
        self.count = 0
        self.num_count = 0

        # Define networks
        self.net_main = resnet38d.Net_CAM(C=self.C, D=self.D)
        sam_path = './pretrained/sam_vit_h.pth'
        self.net_sam = sam_model_registry['vit_h'](checkpoint=sam_path)

        # Initialize networks with ImageNet pretrained weight
        self.net_main.load_state_dict(resnet38d.convert_mxnet_to_torch('./pretrained/resnet_38d.params'), strict=False)

    # Save networks
    def save_model(self, epo, ckpt_path):
        epo_str = str(epo).zfill(3)
        torch.save(self.net_main.module.state_dict(), ckpt_path + '/' + epo_str + 'net_main.pth')

    # Load networks
    def load_model(self, epo, ckpt_path):
        epo_str = str(epo).zfill(3)
        self.net_main.load_state_dict(torch.load(ckpt_path + '/' + epo_str + 'net_main.pth'), strict=True)
        if not self.args.debug:
            self.net_main = torch.nn.DataParallel(self.net_main.to(self.dev))

    # Set networks' phase (train/eval)
    def set_phase(self, phase):

        if phase == 'train':
            self.phase = 'train'
            for name in self.net_names:
                getattr(self, name).train()
            # self.logger.info('Phase : train')

        else:
            self.phase = 'eval'
            for name in self.net_names:
                getattr(self, name).eval()
            # self.logger.info('Phase : eval')

    # Set optimizers and upload networks on multi-gpu
    def train_setup(self):

        args = self.args
        param_main = self.net_main.get_parameter_groups()

        self.opt_main = utils.PolyOptimizer([
            {'params': param_main[0], 'lr': 1 * args.lr, 'weight_decay': args.wt_dec},
            {'params': param_main[1], 'lr': 2 * args.lr, 'weight_decay': 0},  # non-scratch bias
            {'params': param_main[2], 'lr': 10 * args.lr, 'weight_decay': args.wt_dec},  # scratch weight
            {'params': param_main[3], 'lr': 20 * args.lr, 'weight_decay': 0}  # scratch bias
        ],
            lr=args.lr, weight_decay=args.wt_dec, max_step=args.max_step)

        self.logger.info('Poly-optimizer for net_main is defined.')
        self.logger.info('* Base learning rate : ' + str(args.lr))
        self.logger.info('* non-scratch layer weight lr : ' + str(args.lr))
        self.logger.info('* non-scratch layer bias lr : ' + str(2 * args.lr))
        self.logger.info('* scratch layer weight lr : ' + str(10 * args.lr))
        self.logger.info('* scratch layer bias lr : ' + str(20 * args.lr))
        self.logger.info('* Weight decaying : ' + str(args.wt_dec) + ', max step : ' + str(args.max_step))

        self.net_main = torch.nn.DataParallel(self.net_main.to(self.dev))
        self.net_sam = torch.nn.DataParallel(self.net_sam.to(self.dev))
        self.logger.info('Networks are uploaded on multi-gpu.')

        self.nets.append(self.net_main)

    # Unpack data pack from data_loader
    def unpack(self, pack):

        if self.phase == 'train':
            self.img = pack['img'].to(self.dev)
            self.label = pack['label'].to(self.dev)
            self.name = pack['name']
            self.se = pack['se'].to(self.dev)

        if self.phase == 'eval':
            self.img = pack['img']
            for i in range(8):
                self.img[i] = self.img[i].to(self.dev)
            self.label = pack['label'].to(self.dev)
            self.name = pack['name'][0]
            self.se = pack['se']
            for i in range(2):
                self.se[i] = self.se[i].unsqueeze(0).to(self.dev)
            

    # Do forward/backward propagation and call optimizer to update the networks
    def update(self, epo, iter):

        # Tensor dimensions
        B = self.img.shape[0]
        H = self.img.shape[2]
        W = self.img.shape[3]
        C = self.C
        D = self.D
                
        self.net_sam.eval()
        use_cpm = epo>self.args.sstart-1

        ############################################################################################################################
        ######################################################## CPM branch ########################################################
        ############################################################################################################################
        if use_cpm:
        
            # Obtain MS-CAM
            with torch.no_grad():
                self.net_main.eval()
                img_05 = F.interpolate(self.img, scale_factor=0.5, mode='bilinear', align_corners=True)
                img_10 = self.img
                img_15 = F.interpolate(self.img, scale_factor=1.5, mode='bilinear', align_corners=True)
                img_20 = F.interpolate(self.img, scale_factor=2.0, mode='bilinear', align_corners=True)
        
                img_ms = [img_05, img_10, img_15, img_20]
                
                for k, img in enumerate(img_ms):
                    out = self.net_main(img)
                    cam_temp = F.relu(F.interpolate(out['cam'], size=(H,W), mode='bilinear', align_corners=False))
                    cam_temp *= self.label.view(B,C,1,1)
                    
                    if k==0:
                        cam_ms = cam_temp
                    else:
                        cam_ms += cam_temp
                        
                cam_max = F.adaptive_max_pool2d(cam_ms, (1, 1))
                cam_ms = cam_ms / (cam_max + 1e-5) # (B,C,H,W)
                    
            # Sample points from the MS-CAM
            with torch.no_grad():

                img_sam = F.interpolate(denorm(self.img)*255, (self.size_sam, self.size_sam), mode='bilinear', align_corners=True)
                img_sam = img_sam.to(torch.uint8)


                # For efficient inference, we get embedding first                
                features_sam = self.net_sam(run_encoder_only=True, 
                                            transformed_image=img_sam, 
                                            original_image_size=(H,W))
                del img_sam
                
                ############################################### Sample local peaks ###############################################
                points_all = {}
                for i in range(B):
                    points_img = {}
                    for ct in self.label[i].nonzero(as_tuple=False)[:,0]:
                        ct = ct.item()
                        
                        cam_target = cam_ms[i,ct]
                
                        # Global maximum                
                        cam_target_f = cam_target.view(-1)
                        argmax_indices = torch.argmax(cam_target_f)
                        coord_w = argmax_indices // W
                        coord_h = argmax_indices % W
                        peak_max = torch.cat((coord_w.view(1,1),coord_h.view(1,1)), dim=-1) # (1,2)
                        peak_max = peak_max.cpu().detach().numpy()
                
                        # Local maximums
                        cam_target_np = cam_target.cpu().detach().numpy()
                    
                        cam_filtered = ndi.maximum_filter(cam_target_np, size=3, mode='constant')
                        peaks_temp = peak_local_max(cam_filtered, min_distance=20)
                        peaks_valid = peaks_temp[cam_target_np[peaks_temp[:,0],peaks_temp[:,1]]>self.th_multi]
                        
                        # Aggregate all the peaks
                        peaks = np.concatenate((peak_max, peaks_valid[1:]),axis=0) # (NP,2)

                        points = np.flip(peaks,axis=(-1)) * self.size_sam / H
                        points = torch.from_numpy(points).cuda()
                        points_img[ct] = points
                        
                    points_all[i] = points_img                    
                
                ############################################### Get masks using SAM ###############################################
                
                sam_conf = -1e5*torch.ones_like(cam_ms)
                
                for i in range(B):
                    for k in points_all[i].keys():
                        points = points_all[i][k].unsqueeze(0)
                        points_label = torch.ones_like(points[:,:,0])
                        
                        output_sam = self.net_sam(run_decoder_only=True, 
                                          features_sam=features_sam[i].unsqueeze(0), 
                                          original_image_size=(H,W), 
                                          point_coords=points, 
                                          point_labels=points_label)

                        mask = output_sam[0] # (1,3,H,W)
                        conf = output_sam[2] # (1,3,H,W)

                        idx_max_sam = 2 # Empirically, 2 is the best.

                        target_mask = mask[0,idx_max_sam]
                        target_conf = conf[0,idx_max_sam].unsqueeze(0).unsqueeze(0)
                        target_conf = F.interpolate(target_conf, (H,W), mode='bilinear', align_corners=False)[0,0]
                        
                        # Confidence-based aggregation
                        sam_conf[i,k][target_mask] = target_conf[target_mask] * cam_ms[i,k][target_mask].mean() # scalar
                
                temp = sam_conf.max(dim=1)
                pgt_sam = temp[1]
                pgt_score = temp[0]

                # pgt_sam[pgt_score<0] = 20
                # pgt_sam[pgt_score<0] = self.C 
                # pgt_sam[pgt_score<0] = 255 
                pgt_sam[pgt_score < 0] = 255

        ############################################################################################################################
        ####################################################### Main branch ########################################################
        ############################################################################################################################   
                
        self.net_main.train()
        self.opt_main.zero_grad()
        
        loss = 0

        out_main = self.net_main(self.img)
        feat_main = out_main['feat']
        cam_main = out_main['cam']
        pred_main = out_main['pred']
               
        cam_main = F.relu(cam_main)
        cam_max = F.adaptive_max_pool2d(cam_main, (1, 1))
        cam_main = cam_main / (cam_max + 1e-5)
        cam_main = F.interpolate(cam_main, size=(H,W), mode='bilinear', align_corners=False) * self.label.view(B,C,1,1)
        
        ############################################################################################################################
        ###################################################### Loss functions ######################################################
        ############################################################################################################################

        # mere classification loss
        self.loss_cls = self.W[0] * self.bce(pred_main, self.label)
        loss += self.loss_cls
        
        # SAM-Segment Contrasting (SSC)
        feat_main = F.interpolate(feat_main, size=(H,W), mode='bilinear', align_corners=False)
        feat_main = F.normalize(feat_main, dim=1)
        feat_main_ = feat_main.view(B,D,-1) # (B,D,HW) 
        index_ = self.se.view(B,1,-1).long() # (B,1,HW)
        
        
        
        # self.logger.info(f"---- BATCH {iter}, IMAGES: {self.name} ----")
        # self.logger.info(f"feat_main_ shape: {feat_main_.shape}")
        # self.logger.info(f"feat_main_ (detached) overall stats: abs_mean={feat_main_.detach().abs().mean().item():.4e}, min={feat_main_.detach().min().item():.4e}, max={feat_main_.detach().max().item():.4e}, sum_abs={torch.sum(torch.abs(feat_main_.detach())).item():.4e}")
        b_idx = 0 
        # Make sure index_ is defined here correctly as (B, 1, HW) or (B, HW)
        # index_ = self.se.view(self.se.shape[0], 1, -1).long() # Assuming self.se is (B, H, W)

        current_image_index_map_flat = index_[b_idx].view(-1) # Flattened SE map for image b_idx (shape HW)
        current_image_features_flat = feat_main_[b_idx]   # Shape (D, HW)

        unique_segment_ids_in_image = torch.unique(current_image_index_map_flat)
        valid_segment_ids = unique_segment_ids_in_image[unique_segment_ids_in_image > 0] # Exclude ignore index 0

        # self.logger.info(f"  Img {self.name[b_idx]}: Valid (non-zero) segment IDs in its index_ map: {valid_segment_ids.cpu().numpy()}")
        
        if len(valid_segment_ids) > 0:
            for seg_id_to_check in valid_segment_ids[:min(3, len(valid_segment_ids))]: # Check first 3 valid segments
                mask_for_segment = (current_image_index_map_flat == seg_id_to_check)
                if torch.any(mask_for_segment):
                    features_for_this_segment = current_image_features_flat[:, mask_for_segment] # Shape (D, NumPixelsInThisSegment)
                    # self.logger.info(f"    SegID {seg_id_to_check.item()}: Found {features_for_this_segment.shape[1]} pixels. Features abs_mean={features_for_this_segment.abs().mean().item():.4e}, min={features_for_this_segment.min().item():.4e}, max={features_for_this_segment.max().item():.4e}")
                    if features_for_this_segment.abs().mean().item() < 1e-7: # Threshold for being "too zero"
                        self.logger.warning(f"    WARNING: Features for SegID {seg_id_to_check.item()} in Img {self.name[b_idx]} are very close to zero!")
                else:
                    self.logger.warning(f"    SegID {seg_id_to_check.item()} in Img {self.name[b_idx]}: No pixels found for this segment ID (this is unexpected if unique found it).")
        else:
            self.logger.warning(f"  Img {self.name[b_idx]}: No valid (non-zero) segment IDs found in its index_ map (problem with SE map).")    
        
        feat_zero_mask = (torch.norm(feat_main_, dim=1) < 1e-8)  # (B, HW)
        if torch.any(feat_zero_mask):
            for b in range(B):
                zero_pixels = feat_zero_mask[b].sum().item()
                total_pixels = feat_zero_mask[b].numel()
                # self.logger.info(f"Batch {b}: {zero_pixels}/{total_pixels} pixels have zero features")

        
        pt = torch_scatter.scatter_mean(feat_main_.detach(), index_) # (B,D,N)

        if torch.any(torch.isnan(pt)) or torch.any(torch.isinf(pt)):
            self.logger.warning(f"PT PRE-NORM is NaN/Inf for {self.name}")

        # Check for zero vectors in pt before normalization
        # pt shape is (B, D, N), so check along dimension 1 (D dimension)
        pt_norm = torch.norm(pt, dim=1)  # (B, N) - norm along feature dimension
        is_zero_vec = (pt_norm < 1e-8)  # (B, N) - boolean mask for zero/near-zero vectors

        #if torch.any(is_zero_vec):
        #    self.logger.warning(f"PT PRE-NORM contains zero vectors for {self.name}")
            # Optional: Set zero vectors to a small value to avoid NaN in normalization
            # pt[is_zero_vec.unsqueeze(1).expand_as(pt)] = 1e-8

        # Normalize
        pt_normalized = F.normalize(pt, dim=1)

        # Check for NaN after normalization
        nan_mask = torch.isnan(pt_normalized)
        if torch.any(nan_mask):
            self.logger.warning(f"PT POST-NORM is NaN for {self.name}")
            # Log which batch items and segments have NaN
            batch_idx, dim_idx, seg_idx = torch.where(nan_mask)
            if len(batch_idx) > 0:
                self.logger.warning(f"NaN found at batch indices: {batch_idx.unique().tolist()}, segments: {seg_idx.unique().tolist()}")
            # Replace NaN with zeros or small values
            pt_normalized = torch.where(nan_mask, torch.zeros_like(pt_normalized), pt_normalized)

        pt = pt_normalized
        pt = torch.where(torch.isnan(pt), torch.zeros_like(pt), pt)     
        
        zero_mask = (pt_normalized < 1e-6)

        if torch.any(zero_mask):
            for b in range(pt.shape[0]):
                zero_segments = zero_mask[b].nonzero(as_tuple=False).flatten()
                # if len(zero_segments) > 0:
                    # self.logger.info(f"Zero prototypes for segments: {zero_segments.cpu().numpy()}")

        # pt = F.normalize(pt, dim=1)
        index_ = index_.squeeze(1)
        pred_ssc = torch.bmm(pt.permute(0,2,1), feat_main_) # (B,N,HW)

        self.loss_ssc = F.cross_entropy(pred_ssc*self.T, index_, ignore_index=0)
        if not torch.isnan(self.loss_ssc):
            loss += self.loss_ssc
        else:
            print("loss_ssc is NaN!")
            self.loss_ssc = torch.zeros_like(self.loss_cls)
        
        # CAM-based Prompting Module (CPM)
        if use_cpm:            
            cam_bg = 1-cam_main.max(dim=1,keepdims=True)[0]
            cam_main = torch.cat((cam_main, cam_bg), dim=1)
            self.loss_cpm = F.cross_entropy(cam_main, pgt_sam, ignore_index=255)
            
            if not torch.isnan(self.loss_cpm):
                loss += self.loss_cpm
            else:
                print("loss_cpm is NaN!")
                self.loss_cpm = torch.zeros_like(self.loss_cls)
        else:
            self.loss_cpm = torch.zeros_like(self.loss_cls)
            
        _current_losses_for_running_total = [
            self.loss_cls.item() if hasattr(self, 'loss_cls') else 0.0,
            # For ssc and cpm, only add to running total if not NaN, otherwise add 0 for this batch
            # The "loss_ssc is NaN!" message will still print if it's NaN.
            self.loss_ssc.item() if hasattr(self, 'loss_ssc') and self.loss_ssc is not None and not torch.isnan(self.loss_ssc) else 0.0,
            self.loss_cpm.item() if hasattr(self, 'loss_cpm') and self.loss_cpm is not None and not torch.isnan(self.loss_cpm) else 0.0
        ]

        # Ensure self.running_loss has the same length as self.loss_names (3 in this case)
        for i in range(len(self.loss_names)): # self.loss_names was defined in __init__
            self.running_loss[i] += _current_losses_for_running_total[i]

        self.count += 1 # Increment the model's internal batch counter for averaging period

        # Classification accuracy count (if you are using it for 'acc_cls')
        # self.acc_names was ['acc_cls', 'acc_ssc', 'acc_cpm']
        if hasattr(self, 'pred_main') and self.label is not None:
            self.count_rw(self.label, out_main['pred'], 0) # For acc_cls, assuming out_main['pred'] is image-level prediction
            
        if iter % 300 == 0: # Print every 300 iterations
            print(f"Batch {iter}: Current losses - cls: {self.loss_cls.item():.4f}, ssc: {self.loss_ssc.item():.4f}, cpm: {self.loss_cpm.item():.4f}")

        loss.backward()
        self.opt_main.step()
    
    # Initialization for msf-infer
    def infer_init(self):
        n_gpus = torch.cuda.device_count()
        self.net_main_replicas = torch.nn.parallel.replicate(self.net_main.module, list(range(n_gpus)))

    # (Multi-Thread) Infer MSF-CAM and save image/cam_dict/crf_dict
    def infer_multi (self, epo, val_path, dict_path, crf_path, vis=False, dict=False, crf=False, writer=None):

        if self.phase != 'eval':
            self.set_phase('eval')

        epo_str = str(epo).zfill(3)
        gt = self.label[0].cpu().detach().numpy()
        self.gt_cls = np.nonzero(gt)[0]

        _, _, H, W = self.img[2].shape
        n_gpus = torch.cuda.device_count()

        def _work(i, img):
            with torch.no_grad():
                with torch.cuda.device(i % n_gpus):
                    out = self.net_main_replicas[i % n_gpus](img.cuda())
                    cam = out['cam']
                    cam = F.interpolate(cam, (H, W), mode='bilinear', align_corners=False)[0]
                    cam = F.relu(cam)

                    cam = cam.cpu().numpy()
                    cam *= self.label.clone().cpu().view(self.C, 1, 1).numpy() # CHANGED (self.C is 2)
                    # cam *= self.label.clone().cpu().view(20, 1, 1).numpy()

                    if i % 2 == 1:
                        cam = np.flip(cam, axis=-1)
                    return cam

        thread_pool = pyutils.BatchThreader(_work, list(enumerate(self.img)), batch_size=8, prefetch_size=0, processes=8)
        
        cam_list = thread_pool.pop_results()
        cam = np.sum(cam_list, axis=0)
        cam_max = np.max(cam, (1, 2), keepdims=True)
        norm_cam = cam / (cam_max + 1e-5)

        self.cam_dict = {}
        for i in range(self.C):
            if self.label[0, i] > 1e-5:
                self.cam_dict[i] = norm_cam[i]
                
        if vis:
            img_np = denorm(self.img[2][0]).cpu().detach().numpy() # self.img[2] is scale 1.0 original size
            # present_classes_in_cam = sorted(list(self.cam_dict.keys())) # Classes for which CAMs were generated

            # Use self.gt_cls if it's reliably populated from the label from the dataloader,
            # otherwise, iterate through what's in cam_dict if labels are just dummies.
            # self.label comes from pack['label']
            # Let's assume pack['label'] is correctly loaded by VOC12ClsDatasetMSF for now.
            # If not, using self.cam_dict.keys() is more robust for vis.

            # For saving overlays, use the class indices for which CAMs exist
            for c_idx in self.cam_dict.keys(): # c_idx will be 0 (sugarcane) or 1 (weed)
                if c_idx < len(self.categories): # self.categories is ['sugarcane', 'weed']
                    cam_to_vis = norm_cam[c_idx] # norm_cam is (C, H, W)
                    overlayed_image = cam_on_image(img_np, cam_to_vis) # Ensure cam_on_image handles (3,H,W) img_np

                    # Make sure temp_path uses the correct category name
                    class_name_for_file = self.categories[c_idx]
                    temp_path = osp.join(val_path, epo_str + '_' + self.name + '_cam_' + class_name_for_file + '.png')

                    # cam_on_image likely returns (3,H,W) float [0,1] or int [0,255]
                    # plt.imsave expects (H,W,3) for RGB
                    if overlayed_image.shape[0] == 3: # if CHW
                        overlayed_image_for_save = np.transpose(overlayed_image, (1,2,0))
                    else: # if HWC
                        overlayed_image_for_save = overlayed_image

                    # Normalize to [0,1] if it's float and out of range for plt.imsave
                    if overlayed_image_for_save.dtype == np.float32 or overlayed_image_for_save.dtype == np.float64:
                        if overlayed_image_for_save.min() < 0 or overlayed_image_for_save.max() > 1:
                            overlayed_image_for_save = (overlayed_image_for_save - overlayed_image_for_save.min()) / (overlayed_image_for_save.max() - overlayed_image_for_save.min() + 1e-6)

                    plt.imsave(temp_path, overlayed_image_for_save)
                    if writer is not None: # writer is None in our script
                        writer.add_image(self.name+'/'+class_name_for_file, overlayed_image, epo) # epo here is actually epo_str
                else:
                    if hasattr(self, 'logger') and self.logger is not None:
                        self.logger.warning(f"Class index {c_idx} from cam_dict is out of bounds for self.categories list (len {len(self.categories)}) for image {self.name}")
                    else:
                        print(f"Warning: Class index {c_idx} from cam_dict is out of bounds for self.categories list (len {len(self.categories)}) for image {self.name}")


        # if vis:
        #     img_np = denorm(self.img[2][0]).cpu().detach().numpy()
        #     for c in self.gt_cls:
        #         temp = cam_on_image(img_np, norm_cam[c])
        #         temp_path = osp.join(val_path, epo_str + '_' + self.name + '_cam_' + self.categories[c] + '.png')
        #         plt.imsave(temp_path, np.transpose(temp, (1,2,0)))
        #         if writer is not None:
        #             writer.add_image(self.name+'/'+self.categories[c], temp, epo)

        if dict:
            np.save(osp.join(dict_path, self.name + '.npy'), self.cam_dict)

        if crf:
            for a in self.args.alphas:
                crf_dict = _crf_with_alpha(self.cam_dict, self.name, alpha=a)
                np.save(osp.join(crf_path, str(a).zfill(2), self.name + '.npy'), crf_dict)

    # Print loss/accuracy (and re-initialize them)
    def print_log(self, epo, iter, writer):

        loss_str = ''
        acc_str = ''

        for i in range(len(self.loss_names)):
            loss_str += self.loss_names[i] + ' : ' + str(round(self.running_loss[i] / self.count, 5)) + ', '
            writer.add_scalar('Loss/'+self.loss_names[i], round(self.running_loss[i] / self.count, 5), iter)

        for i in range(len(self.acc_names)):
            if self.right_count[i] != 0:
                acc = 100 * self.right_count[i] / (self.right_count[i] + self.wrong_count[i])
                acc_str += self.acc_names[i] + ' : ' + str(round(acc, 2)) + ', '
                self.accs[i] = acc
                writer.add_scalar('Acc/'+self.acc_names[i], round(acc, 2), iter)
        
        # self.logger.info(loss_str[:-2])
        # self.logger.info(acc_str[:-2])

        self.running_loss = [0] * len(self.loss_names)
        self.right_count = [0] * len(self.acc_names)
        self.wrong_count = [0] * len(self.acc_names)
        self.count = 0

    def count_rw(self, label, out, idx):
        for b in range(self.bs):
            out = out[:,:self.C] # To ignore bg prediction
            gt = label[b].cpu().detach().numpy()
            gt_cls = np.nonzero(gt)[0]
            num = len(np.nonzero(gt)[0])
            pred = out[b].cpu().detach().numpy()
            pred_cls = pred.argsort()[-num:][::-1]

            for c in gt_cls:
                if c in pred_cls:
                    self.right_count[idx] += 1
                else:
                    self.wrong_count[idx] += 1

    # Relu and Scale
    def scale(self, cam):
        cam = F.relu(cam)
        cam_max = F.adaptive_max_pool2d(cam, (1,1))
        cam /= cam_max+1e-5
        return cam

    # Max_norm
    def max_norm(self, cam_cp):
        N, C, H, W = cam_cp.size()
        cam_cp = F.relu(cam_cp)
        max_v = torch.max(cam_cp.view(N, C, -1), dim=-1)[0].view(N, C, 1, 1)
        min_v = torch.min(cam_cp.view(N, C, -1), dim=-1)[0].view(N, C, 1, 1)
        cam_cp = F.relu(cam_cp - min_v - 1e-5) / (max_v - min_v + 1e-5)
        return cam_cp
    
    def sample_target_class(self, label):
        B = label.shape[0]
        label_target = torch.zeros(B, self.C).cuda()
        for i in range(B):
            label_idx = torch.nonzero(label[i], as_tuple=False)
            rand_idx = torch.randint(0, len(label_idx), (1,))
            target = label_idx[rand_idx][0]
            label_target[i, target] = 1
        return label_target