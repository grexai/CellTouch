"""Anisotropic 3D U-Net.

Downsampling is driven by an explicit list of pool kernels rather than a depth
count, because these stacks have 13-150 slices against 150-2048 pixels in
plane. Pooling z on the first two levels would collapse it before xy has caught
up, so the default config halves xy twice before touching z.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(norm, channels):
    if norm == "instance":
        return nn.InstanceNorm3d(channels, affine=True)
    if norm == "batch":
        return nn.BatchNorm3d(channels)
    raise ValueError(f"unknown norm {norm!r}")


class ConvBlock(nn.Module):
    """Two convolutions, the nnU-Net workhorse block.

    ``kernel_size`` defaults to isotropic 3x3x3 but a stage can be given
    ``(1, 3, 3)`` instead - see ``_stage_kernel_size``.
    """

    def __init__(self, in_channels, out_channels, norm="instance", stride=1,
                 kernel_size=(3, 3, 3)):
        super().__init__()
        padding = tuple(k // 2 for k in kernel_size)
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=padding, bias=False),
            _norm(norm, out_channels),
            nn.LeakyReLU(1e-2, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size, padding=padding, bias=False),
            _norm(norm, out_channels),
            nn.LeakyReLU(1e-2, inplace=True),
        )

    def forward(self, x):
        return self.body(x)


def _stage_kernel_size(stage, pool_kernels, conv_kernels=None):
    """(1, 3, 3) at resolutions z has not been pooled at yet, else (3, 3, 3).

    Mirrors the pooling schedule: with z still at full resolution, an
    isotropic kernel already reaches further per-object in z than in xy
    (nuclei can span as few as 5 slices), so convolutions stay xy-only until
    the first pool that touches z brings the two into comparable scale.

    That "has z been pooled yet" test is only a proxy for "are the two axes at
    a comparable physical scale". It holds for the default schedule but breaks
    for one that pools xy several times before touching z: every stage before
    the first z pool then gets an xy-only kernel, and the network never mixes
    information along z at all. Pass ``conv_kernels`` - one kernel per stage -
    to set the schedule explicitly instead of deriving it.
    """
    if conv_kernels is not None:
        return tuple(conv_kernels[stage])
    z_pooled = 1
    for kernel in pool_kernels[:stage]:
        z_pooled *= kernel[0]
    return (1, 3, 3) if z_pooled == 1 else (3, 3, 3)


class UNet3D(nn.Module):
    def __init__(self, in_channels=1, num_classes=3, base_features=32,
                 max_features=320, pool_kernels=((1, 2, 2), (1, 2, 2), (2, 2, 2),
                                                 (2, 2, 2), (2, 2, 2)),
                 norm="instance", deep_supervision=True, conv_kernels=None):
        super().__init__()
        self.pool_kernels = [tuple(k) for k in pool_kernels]
        if conv_kernels is not None:
            conv_kernels = [tuple(k) for k in conv_kernels]
            if len(conv_kernels) != len(self.pool_kernels) + 1:
                raise ValueError(
                    f"conv_kernels has {len(conv_kernels)} entries but there are "
                    f"{len(self.pool_kernels) + 1} stages")
        self.conv_kernels = conv_kernels
        self.deep_supervision = deep_supervision
        n_stages = len(self.pool_kernels) + 1

        features = [min(base_features * 2 ** i, max_features) for i in range(n_stages)]
        self.features = features

        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        previous = in_channels
        for stage in range(n_stages):
            kernel_size = _stage_kernel_size(stage, self.pool_kernels,
                                             self.conv_kernels)
            self.encoders.append(ConvBlock(previous, features[stage], norm,
                                           kernel_size=kernel_size))
            if stage < n_stages - 1:
                kernel = self.pool_kernels[stage]
                self.downsamples.append(nn.MaxPool3d(kernel, stride=kernel))
            previous = features[stage]

        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.heads = nn.ModuleList()
        for stage in range(n_stages - 2, -1, -1):
            kernel = self.pool_kernels[stage]
            self.upsamples.append(
                nn.ConvTranspose3d(features[stage + 1], features[stage],
                                   kernel, stride=kernel))
            decoder_kernel_size = _stage_kernel_size(stage, self.pool_kernels,
                                                     self.conv_kernels)
            self.decoders.append(ConvBlock(2 * features[stage], features[stage], norm,
                                           kernel_size=decoder_kernel_size))
            self.heads.append(nn.Conv3d(features[stage], num_classes, 1))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(module.weight, a=1e-2, nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        skips = []
        for stage, encoder in enumerate(self.encoders):
            x = encoder(x)
            if stage < len(self.downsamples):
                skips.append(x)
                x = self.downsamples[stage](x)

        logits = []
        for upsample, decoder, head in zip(self.upsamples, self.decoders, self.heads):
            x = upsample(x)
            skip = skips.pop()
            if x.shape[2:] != skip.shape[2:]:   # odd sizes after pooling
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear",
                                  align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
            logits.append(head(x))

        # Coarsest first -> finest first, so logits[0] is the full-resolution map.
        logits = logits[::-1]
        return logits if (self.deep_supervision and self.training) else logits[0]


def build_model(cfg):
    return UNet3D(
        in_channels=cfg.model.in_channels,
        num_classes=cfg.model.num_classes,
        base_features=cfg.model.base_features,
        max_features=cfg.model.max_features,
        pool_kernels=cfg.model.pool_kernels,
        norm=cfg.model.norm,
        deep_supervision=cfg.model.deep_supervision,
        conv_kernels=cfg.model.get("conv_kernels"),
    )
