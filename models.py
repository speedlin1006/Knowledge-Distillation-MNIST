"""Shared model, augmentation, loss and terminal evaluation."""
from common import torch, sha
import torch.nn as nn
import torch.nn.functional as F


def mlp(width, input_dropout=0., hidden_dropout=0.):
    layers = []
    if input_dropout:
        layers.append(nn.Dropout(input_dropout))
    for n_in in (784, width):
        layers.extend([nn.Linear(n_in, width), nn.ReLU()])
        if hidden_dropout:
            layers.append(nn.Dropout(hidden_dropout))
    return nn.Sequential(*layers, nn.Linear(width, 10))


def build(cfg):
    return mlp(cfg["width"], cfg["input_dropout"], cfg["hidden_dropout"])


def fingerprint(model):
    return sha(b"".join(p.detach().cpu().contiguous().numpy().tobytes()
                        for p in model.parameters()))


@torch.no_grad()
def constrain(model, radius):
    for layer in model:
        if isinstance(layer, nn.Linear):
            w = layer.weight
            norm = torch.linalg.vector_norm(w, dim=1, keepdim=True)
            w.mul_(radius / norm.clamp_min_(radius))


def translations(radius, device):
    # Each row maps destination pixels to source indices. Column 784 is zero padding.
    pixels = torch.arange(784)
    rows = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y, x = pixels // 28 - dy, pixels % 28 - dx
            inside = (y >= 0) & (y < 28) & (x >= 0) & (x < 28)
            rows.append(torch.where(inside, 28*y + x, 784))
    return torch.stack(rows).to(device)


def translate(x, table, choices):
    return F.pad(x, (0, 1)).gather(1, table.index_select(0, choices))


def objective(z, y, teacher_logits=None, temperature=1., alpha=0.):
    ce = F.cross_entropy(z, y)
    if teacher_logits is None:
        return ce, ce.detach(), ce.new_zeros(())
    log_q = F.log_softmax(z / temperature, dim=1)
    p = F.softmax(teacher_logits.detach() / temperature, dim=1)
    kd = F.kl_div(log_q, p, reduction="batchmean") * temperature**2
    return (1-alpha)*ce + alpha*kd, ce.detach(), kd.detach()


@torch.no_grad()
def logits(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(1024)])


def evaluate(z, labels):
    if z.shape != (len(labels), 10) or not torch.isfinite(z).all():
        raise ValueError("invalid logits")
    pred = z.argmax(1)
    cm = (10*labels + pred).bincount(minlength=100).view(10, 10)
    n = labels.numel()
    correct = cm.diag().sum().item()
    support = cm.sum(1)
    return dict(n=n, correct=correct, errors=n-correct, accuracy_pct=100*correct/n,
                recall_3_pct=100*cm[3, 3].item()/support[3].item() if support[3] else None,
                confusion=cm.tolist())


def calibrate(z, exp):
    adjusted = z.clone()
    if exp == "EXP05":
        adjusted[:, 3] += 3.5
    elif exp == "EXP06":
        adjusted[:, 7:9] -= 7.6
    else:
        raise ValueError(exp)
    return adjusted
