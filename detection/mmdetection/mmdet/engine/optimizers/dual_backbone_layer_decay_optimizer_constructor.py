from mmengine.optim import DefaultOptimWrapperConstructor
from mmdet.registry import OPTIM_WRAPPER_CONSTRUCTORS
import torch.nn as nn

@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class DualBackboneLayerDecayOptimizerConstructor(DefaultOptimWrapperConstructor):
    def add_params(self, params, module, prefix=''):
        """Add parameters of module to params list."""
        # Get parameter-wise options
        custom_keys = self.paramwise_cfg.get('custom_keys', {})
        # num_layers for decay
        num_layers = self.paramwise_cfg.get('num_layers', 12)
        decay_rate = self.paramwise_cfg.get('decay_rate', 0.8)
        decay_type = self.paramwise_cfg.get('decay_type', 'layer_wise')
        
        parameter_groups = {}
        # Access optimizer config correctly
        base_lr = self.optimizer_cfg.get('lr', None)
        weight_decay = self.optimizer_cfg.get('weight_decay', None)

        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue

            # Apply weight decay and lr scaling for base parameters
            param_group_cfg = {'weight_decay': weight_decay, 'lr': base_lr}

            # Apply layer-wise decay for backbones
            if 'backbone1' in name or 'backbone2' in name:
                # Extract layer index for layer-wise decay
                layer_id = self._get_layer_id(name)
                if layer_id is not None:
                    scale = decay_rate ** (num_layers - layer_id - 1)
                    param_group_cfg['lr'] = base_lr * scale

            # Apply custom rules for specific parts
            is_custom_key = False
            for key, cfg in custom_keys.items():
                if key in name:
                    is_custom_key = True
                    lr_mult = cfg.get('lr_mult', 1.0)
                    decay_mult = cfg.get('decay_mult', 1.0)
                    param_group_cfg['lr'] = base_lr * lr_mult
                    param_group_cfg['weight_decay'] = weight_decay * decay_mult

            # Handle normalization layers and bias terms
            if not is_custom_key:
                if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                    param_group_cfg['weight_decay'] = 0.0
                elif 'bias' in name:
                    param_group_cfg['weight_decay'] = 0.0

            # Generate parameter group name
            param_group_name = self._get_param_group_name(name, param_group_cfg)
            
            # Add parameters with same config to same group
            if param_group_name not in parameter_groups:
                parameter_groups[param_group_name] = {
                    'params': [],
                    **param_group_cfg
                }
            parameter_groups[param_group_name]['params'].append(param)

        params.extend(parameter_groups.values())
    
    def _get_layer_id(self, name):
        """Get layer id from parameter name."""
        if 'layers' in name:
            try:
                layer_id = int(name.split('layers.')[1].split('.')[0])
                return layer_id
            except (IndexError, ValueError):
                return None
        return None
    
    def _get_param_group_name(self, name, param_group_cfg):
        """Generate parameter group name based on parameter name and config."""
        name_list = []
        name_list.append(f"lr{param_group_cfg['lr']}")
        name_list.append(f"wd{param_group_cfg['weight_decay']}")
        
        return '_'.join(name_list)