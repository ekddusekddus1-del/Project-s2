"""ZipEnhancer generator (ModelScope speech_zipenhancer_ans_multiloss_16k_base) without the modelscope runtime.

Adapted from modelscope/models/audio/ans/zipenhancer.py (Apache-2.0, ModelScope commit
d5e038e15ac9166ba23091c07265b165b8b5543e): only the ZipEnhancer nn.Module and its config are kept.
Interface matches src/mpnet.py: forward(mag [B,F,T], pha [B,F,T]) -> (mag, pha, com [B,F,T,2]).
"""
import torch
import torch.nn as nn

from .layers.generator import DenseEncoder, MappingDecoder, PhaseDecoder
from .layers.scaling import ScheduledFloat
from .layers.zipenhancer_layer import Zipformer2DualPathEncoder

CONFIG = dict(  # configuration.json of the ModelScope model
    dense_channel=64, num_tsconformers=4, model_num_spks=1, batch_first=True,
    former_name="Zipformer2DualPathEncoder",
    former_conf=dict(num_encoder_layers=[1, 1, 1, 1], downsampling_factor=[1, 2, 2, 1],
                     f_downsampling_factor=[1, 2, 2, 1], encoder_dim=[64, 64, 64, 64], pos_dim=24, num_heads=4,
                     query_head_dim=12, pos_head_dim=4, value_head_dim=8, feedforward_dim=[256, 256, 256, 256],
                     cnn_module_kernel=15, causal=False, encoder_unmasked_dim=64, warmup_batches=4000.0))


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self


class ZipEnhancer(nn.Module):
    def __init__(self, h=None):
        super().__init__()
        h = AttrDict(h or CONFIG)
        self.h = h
        self.dense_encoder = DenseEncoder(h, in_channel=2)
        self.TSConformer = Zipformer2DualPathEncoder(output_downsampling_factor=1,
                                                     dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
                                                     **h.former_conf)
        self.mask_decoder = MappingDecoder(h, out_channel=h.model_num_spks)
        self.phase_decoder = PhaseDecoder(h, out_channel=h.model_num_spks)

    def forward(self, noisy_mag, noisy_pha):  # [B, F, T]
        x = torch.stack((noisy_mag, noisy_pha), dim=1).transpose(2, 3)      # [B, 2, T, F]
        x = self.TSConformer(self.dense_encoder(x))
        mag = self.mask_decoder(x)[:, 0].transpose(1, 2)                     # [B, F, T]
        pha = self.phase_decoder(x)[:, 0].transpose(1, 2)
        com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
        return mag, pha, com
