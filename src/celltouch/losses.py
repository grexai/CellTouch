"""Losses for the three target modes: binary, 3-class and flows.

All three weight deep-supervision heads the same way - halved per level
with the coarsest dropped - so the only difference between the rows of
the representation table is what is being predicted.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flows import aux_layout


class SoftDiceLoss(nn.Module):
    """Batch-averaged soft Dice over the non-background classes.

    Background is excluded: at 1-13% foreground it would dominate the score and
    a model that predicts nothing would already look good.
    """

    def __init__(self, smooth=1e-5, ignore_background=True):
        super().__init__()
        self.smooth = smooth
        self.ignore_background = ignore_background

    def forward(self, logits, target):
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        onehot = F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3).float()

        first = 1 if self.ignore_background else 0
        probs, onehot = probs[:, first:], onehot[:, first:]

        axes = (0, 2, 3, 4)   # pool over the batch, nnU-Net style
        intersection = (probs * onehot).sum(axes)
        denominator = probs.sum(axes) + onehot.sum(axes)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """ce_weight * CE + dice_weight * softDice, over deep-supervision heads."""

    def __init__(self, class_weights=None, ce_weight=1.0, dice_weight=1.0):
        super().__init__()
        weights = None if class_weights is None else torch.tensor(class_weights)
        self.register_buffer("class_weights", weights)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.dice = SoftDiceLoss()
        self.aux_targets = ()

    def _single(self, logits, target):
        # Always score in float32: under bfloat16 autocast the softmax tail and
        # the Dice denominator lose too much precision, and cross_entropy
        # refuses a float32 class-weight tensor against bfloat16 logits.
        logits = logits.float()
        ce = F.cross_entropy(logits, target, weight=self.class_weights)
        return self.ce_weight * ce + self.dice_weight * self.dice(logits, target)

    def forward(self, logits, target):
        if torch.is_tensor(logits):
            return self._single(logits, target)

        # Deep supervision: halve the weight per level, drop the coarsest
        # (nnU-Net does the same - it is too small to carry useful gradient).
        weights = [0.5 ** i for i in range(len(logits))]
        weights[-1] = 0.0
        total_weight = sum(weights)

        loss = logits[0].new_zeros(())
        for weight, level_logits in zip(weights, logits):
            if weight == 0.0:
                continue
            downsampled = _downsample_target(target, level_logits.shape[2:])
            loss = loss + weight * self._single(level_logits, downsampled)
        return loss / total_weight


class BinaryLoss(nn.Module):
    """BCE + soft Dice on a single foreground logit, over deep-supervision heads.

    The plain-U-Net baseline. One output channel, no boundary class and no
    flows, so nothing in the target distinguishes the surface *between* two
    touching nuclei from the outside of an isolated one - which is precisely
    the reference the other representations have to beat, and the reason its
    connected-component decoding fuses every touching pair.

    Dice is taken on the sigmoid rather than a softmax over a background and a
    foreground channel: with one logit the two are equivalent up to
    parameterisation, and the background channel carries no information a
    complement does not already have.
    """

    def __init__(self, bce_weight=1.0, dice_weight=1.0, pos_weight=None,
                 smooth=1e-5):
        super().__init__()
        weight = None if pos_weight is None else torch.tensor(float(pos_weight))
        self.register_buffer("pos_weight", weight)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        # Named for symmetry with FlowLoss so callers can report heads uniformly.
        self.aux_targets = ()

    def _single(self, logits, target):
        # float32 for the same reason as CombinedLoss: the Dice denominator
        # and the BCE tail both lose too much precision under bfloat16.
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, target,
                                                 pos_weight=self.pos_weight)
        probs = torch.sigmoid(logits)
        axes = (0, 2, 3, 4)          # pool over the batch, nnU-Net style
        intersection = (probs * target).sum(axes)
        denominator = probs.sum(axes) + target.sum(axes)
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth)
        return self.bce_weight * bce + self.dice_weight * (1.0 - dice.mean())

    def forward(self, logits, target):
        if torch.is_tensor(logits):
            return self._single(logits, target)

        weights = [0.5 ** i for i in range(len(logits))]
        weights[-1] = 0.0
        total_weight = sum(weights)

        loss = logits[0].new_zeros(())
        for weight, level_logits in zip(weights, logits):
            if weight == 0.0:
                continue
            downsampled = _downsample_mask(target, level_logits.shape[2:])
            loss = loss + weight * self._single(level_logits, downsampled)
        return loss / total_weight


class ThreeClassAuxLoss(nn.Module):
    """Weighted CE + soft Dice over channels 0-2, plus auxiliary heads from 3.

    The only loss here that mixes a softmax over one group of channels with
    independent sigmoid/regression terms on the rest. It exists for one grid
    cell - three-class supervision *plus* a contact channel - which asks
    whether contact adds anything on top of a boundary class rather than
    instead of one.

    Aux terms are computed by FlowLoss._aux_loss, so a channel costs exactly
    the same here as it does on a flow head.
    """

    def __init__(self, class_weights=None, ce_weight=1.0, dice_weight=1.0,
                 aux_targets=(), aux_weights=None, distance_scale=5.0,
                 separation_scale=40.0, boundary_pos_weight=None,
                 contact_pos_weight=None):
        super().__init__()
        self.semantic = CombinedLoss(class_weights, ce_weight, dice_weight)
        self.aux = FlowLoss(aux_targets=aux_targets, aux_weights=aux_weights,
                            distance_scale=distance_scale,
                            separation_scale=separation_scale,
                            boundary_pos_weight=boundary_pos_weight,
                            contact_pos_weight=contact_pos_weight)
        self.aux_layout = aux_layout(aux_targets, first=3)
        self.aux_targets = [name for name, _ in self.aux_layout]

    def _single(self, logits, classes, aux):
        logits = logits.float()
        loss = self.semantic._single(logits[:, :3], classes)
        for (name, channel), target in zip(self.aux_layout, aux):
            weight = self.aux.aux_weights.get(name, 1.0)
            if weight:
                loss = loss + weight * self.aux._aux_loss(
                    name, logits[:, channel], target, (classes > 0).float())
        return loss

    def forward(self, prediction, target):
        classes, *aux = target
        if len(aux) != len(self.aux_targets):
            raise ValueError(f"ThreeClassAuxLoss got {len(aux)} aux target(s) "
                             f"but was built for {self.aux_targets}")
        if torch.is_tensor(prediction):
            return self._single(prediction, classes, aux)

        weights = [0.5 ** i for i in range(len(prediction))]
        weights[-1] = 0.0
        total = sum(weights)
        loss = prediction[0].new_zeros(())
        for weight, level in zip(weights, prediction):
            if weight == 0.0:
                continue
            size = level.shape[2:]
            lvl_classes = _downsample_target(classes, size)
            lvl_aux = [F.interpolate(a.unsqueeze(1), size=size,
                                     mode="nearest").squeeze(1) for a in aux]
            loss = loss + weight * self._single(level, lvl_classes, lvl_aux)
        return loss / total


class FlowLoss(nn.Module):
    """MSE on the 3 flow channels + BCE on foreground, plus optional aux heads.

    Targets are multiplied by ``flow_scale`` (Cellpose uses 5) so the flow term
    is not dwarfed by the foreground term: unit vectors otherwise produce
    gradients an order of magnitude smaller than the classification loss.

    The flow MSE is restricted to foreground voxels. Background flows are zero
    by construction, so including them would let the network drive the loss
    down by predicting nothing over the 90%+ of the volume that is empty.

    ``aux_targets`` turns on the two channels Omnipose has and a plain
    Cellpose-style head does not:

    ``distance``  regression of the multi-label distance field, scaled by
                  ``distance_scale`` for the same conditioning reason as the
                  flows. Unlike the flow term this is scored over *every*
                  voxel, not just foreground: the background target is a
                  genuine zero rather than an absent value, and a field that is
                  only defined inside the mask cannot be thresholded to
                  recover one. This is what gives postprocessing a signal that
                  dips between touching nuclei, which binary foreground cannot
                  express.
    ``boundary``  BCE on the instance boundary shell - the surface between two
                  touching nuclei, supervised directly rather than left for the
                  advection step to discover.
    """

    def __init__(self, flow_weight=1.0, foreground_weight=1.0, flow_scale=5.0,
                 aux_targets=(), aux_weights=None, distance_scale=5.0,
                 separation_scale=40.0, boundary_pos_weight=None,
                 contact_pos_weight=None, flow_channels=3):
        super().__init__()
        self.flow_weight = flow_weight
        self.foreground_weight = foreground_weight
        self.flow_scale = flow_scale
        self.distance_scale = distance_scale
        self.separation_scale = separation_scale
        # 3 for a flow head, 0 for a foreground-only head. At 0 the flow term
        # is skipped entirely and foreground moves to channel 0, which is what
        # lets an auxiliary channel be trained without flows underneath it.
        self.flow_channels = flow_channels
        self.aux_layout = aux_layout(aux_targets, flow_channels)
        self.aux_targets = [name for name, _ in self.aux_layout]
        self.aux_weights = dict(aux_weights or {})
        # A buffer, not a bare float, so .to(device) carries it with the module.
        self.register_buffer(
            "boundary_pos_weight",
            None if boundary_pos_weight is None
            else torch.tensor(float(boundary_pos_weight)))
        self.register_buffer(
            "contact_pos_weight",
            None if contact_pos_weight is None
            else torch.tensor(float(contact_pos_weight)))

    def _aux_loss(self, name, logits, target, foreground):
        if name == "distance":
            return F.mse_loss(logits, target / self.distance_scale)
        if name == "boundary":
            # The shell is ~6% of voxels in a sampled patch, so unweighted BCE
            # is minimised fastest by predicting near-zero everywhere: measured
            # after 9 epochs it put *lower* probability on true shell voxels
            # (0.338) than on the rest of the foreground (0.389), i.e. it had
            # learned the prior rather than the boundary. pos_weight ~ neg/pos
            # restores the balance between the two terms.
            return F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=self.boundary_pos_weight)
        if name == "contact":
            # ~10% of foreground at a 0.5um shell, but only ~1% of the volume,
            # so the same positive weighting the boundary head needs applies.
            return F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=self.contact_pos_weight)
        if name == "separation":
            # Distance to the nearest inter-instance contact, scaled the same
            # way the flows and the distance field are so the terms stay
            # comparable. Scored over every voxel: the target is a genuine
            # value everywhere, and the field is only useful downstream if it
            # can be thresholded outside the mask as well as inside.
            return F.mse_loss(logits, target / self.separation_scale)
        raise ValueError(f"no loss defined for aux target {name!r}")

    def _single(self, prediction, flows, foreground, aux):
        prediction = prediction.float()
        n = self.flow_channels
        foreground_logits = prediction[:, n]

        loss = self.foreground_weight * F.binary_cross_entropy_with_logits(
            foreground_logits, foreground)
        if n:
            mask = foreground.unsqueeze(1)
            squared = (prediction[:, :n] - flows * self.flow_scale) ** 2
            flow_loss = (squared * mask).sum() / mask.sum().clamp_min(1.0) / n
            loss = loss + self.flow_weight * flow_loss

        for (name, channel), target in zip(self.aux_layout, aux):
            weight = self.aux_weights.get(name, 1.0)
            if weight:
                loss = loss + weight * self._aux_loss(
                    name, prediction[:, channel], target, foreground)
        return loss

    def forward(self, prediction, target):
        if self.flow_channels:
            flows, foreground, *aux = target
        else:
            flows, (foreground, *aux) = None, target
        if len(aux) != len(self.aux_targets):
            raise ValueError(f"FlowLoss got {len(aux)} aux target(s) but was "
                             f"built for {self.aux_targets}")
        if torch.is_tensor(prediction):
            return self._single(prediction, flows, foreground, aux)

        weights = [0.5 ** i for i in range(len(prediction))]
        weights[-1] = 0.0
        total_weight = sum(weights)

        loss = prediction[0].new_zeros(())
        for weight, level in zip(weights, prediction):
            if weight == 0.0:
                continue
            size = level.shape[2:]
            level_flows = (F.interpolate(flows, size=size, mode="nearest")
                           if flows is not None else None)
            level_foreground = F.interpolate(
                foreground.unsqueeze(1), size=size, mode="nearest").squeeze(1)
            # Nearest, like the flows: the distance field is subsampled rather
            # than averaged, so a coarse head is trained against real values
            # from the level below instead of blurred ones straddling a neck.
            level_aux = [F.interpolate(a.unsqueeze(1), size=size,
                                       mode="nearest").squeeze(1) for a in aux]
            loss = loss + weight * self._single(level, level_flows,
                                                level_foreground, level_aux)
        return loss / total_weight


def _downsample_target(target, size):
    """Nearest-neighbour label downsampling to a deep-supervision head's size."""
    if tuple(target.shape[1:]) == tuple(size):
        return target
    resized = F.interpolate(target[:, None].float(), size=size, mode="nearest")
    return resized[:, 0].long()


def _downsample_mask(target, size):
    """Nearest-neighbour downsampling of a (B, 1, Z, Y, X) float mask.

    Separate from _downsample_target because that one casts back to long for
    cross-entropy, which would quantise a float mask to 0/1 integers and then
    fail BCE's dtype check.
    """
    if tuple(target.shape[2:]) == tuple(size):
        return target
    return F.interpolate(target, size=tuple(size), mode="nearest")
