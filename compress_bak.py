import os, sys, warnings
warnings.filterwarnings('ignore')
from functools import partial
from typing import Sequence
from copy import deepcopy

import torch
import torch_pruning as tp
from thop import clever_format, profile

from ultralytics import RTDETR
from ultralytics.utils.torch_utils import select_device

from ultralytics.nn.modules import *

class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

class RepConvPruner(tp.pruner.BasePruningFunc):
    def prune_out_channels(self, layer: RepConv, idxs: Sequence[int]):
        layer.c2 = layer.c2 - len(idxs)
        
        tp.prune_conv_out_channels(layer.conv1.conv, idxs)
        tp.prune_conv_out_channels(layer.conv2.conv, idxs)
        tp.prune_batchnorm_out_channels(layer.conv1.bn, idxs)
        tp.prune_batchnorm_out_channels(layer.conv2.bn, idxs)
        return layer
    
    def prune_in_channels(self, layer: RepConv, idxs: Sequence[int]):
        layer.c1 = layer.c1 - len(idxs)
        
        tp.prune_conv_in_channels(layer.conv1.conv, idxs)
        tp.prune_conv_in_channels(layer.conv2.conv, idxs)
        return layer

    def get_out_channels(self, layer: RepConv):
        return layer.c2

    def get_in_channels(self, layer: RepConv):
        return layer.c1

    def get_in_channel_groups(self, layer: RepConv):
        return layer.g
    
    def get_out_channel_groups(self, layer: RepConv):
        return layer.g

class RTDETRDecoderPruner(tp.pruner.BasePruningFunc):
    def prune_in_channels(self, layer: RTDETRDecoder, idxs: Sequence[int]):
        return layer
    
    def prune_out_channels(self, layer: RTDETRDecoder, idxs: Sequence[int]):
        return layer
    
    def get_out_channels(self, layer: RTDETRDecoder):
        return 1

    def get_in_channels(self, layer: RTDETRDecoder):
        return 1
    
    def get_in_channel_groups(self, layer: RTDETRDecoder):
        return 1
    
    def get_out_channel_groups(self, layer: RTDETRDecoder):
        return 1

if __name__ == '__main__':
    device = select_device('0')
    print(device)
    
    example_inputs = torch.randn((1, 3, 640, 640)).to(device)
    model = RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml')
    model = model.model.to(device).eval()
    
    imp = tp.importance.LAMPImportance(p=2)
    pruner_entry = partial(tp.pruner.MagnitudePruner, global_pruning=True)
    
    unwrapped_parameters = []
    ignored_layers = []
    pruning_ratio_dict = {}
    customized_pruners = {}
    round_to = None
    
    # customized_pruners[RTDETRDecoder] = RTDETRDecoderPruner()
    for k, m in model.named_modules():
        if isinstance(m, AIFI):
            ignored_layers.append(m)
        if isinstance(m, RTDETRDecoder):
            ignored_layers.append(m)
        if isinstance(m, RepConv):
            ignored_layers.append(m)
    
    # print(ignored_layers)
    # Here we fix iterative_steps=200 to prune the model progressively with small steps 
    # until the required speed up is achieved.
    pruner = pruner_entry(
        model,
        example_inputs,
        importance=imp,
        iterative_steps=10,
        pruning_ratio=1.0,
        pruning_ratio_dict=pruning_ratio_dict,
        max_pruning_ratio=1.0,
        ignored_layers=ignored_layers,
        unwrapped_parameters=unwrapped_parameters,
        customized_pruners=customized_pruners,
        round_to=round_to,
        root_module_types=[torch.nn.Conv2d, torch.nn.Linear]
        # root_module_types=[nn.Conv2d, nn.Linear, DiverseBranchBlock]
        # root_module_types=[nn.Conv2d, nn.Linear, nn.LayerNorm, LayerNorm]
        # root_module_types=[nn.Conv2d, nn.Linear, DyHeadBlock_Prune]
        # root_module_types=[nn.Conv2d, nn.Linear, RepConvN]
    )
    
    base_model = deepcopy(model)
    with HiddenPrints():
        try:
            ori_flops, ori_params = tp.utils.count_ops_and_params(base_model, example_inputs)
        except:
            ori_flops, ori_params = profile(base_model, [example_inputs])
    ori_flops = ori_flops * 2.0
    ori_flops_f, ori_params_f = clever_format([ori_flops, ori_params], "%.3f")
    
    
    
    for i in range(10):
        pruner.step(interactive=False)
        with HiddenPrints():
            try:
                prune_flops, prune_params = tp.utils.count_ops_and_params(model, example_inputs)
            except:
                prune_flops, prune_params = profile(model, [example_inputs])
        prune_flops = prune_flops * 2.0
        prune_flops_f, prune_params_f = clever_format([prune_flops, prune_params], "%.3f")
        model(example_inputs)
        print(f"flops:{ori_flops_f}-{prune_flops_f} params{ori_params_f}-{prune_params_f}")
    
    
    