"""Gates that inject a forward self-model's prediction back into the main model.

Both systems in the paper train the transformer alongside its forward self-model,
with the model's prediction of the later state added back into the residual
stream through a learned, zero-initialized gate. Zero initialization means the
injection starts at exactly zero and grows only as far as training finds it
useful, so the gate is a strict addition to the plain model rather than a
perturbation of it.

The battery itself always reads the model in its standalone (non-injected) mode
with a freshly trained instrument forward model, so nothing downstream of
training depends on the gate.
"""

import torch
import torch.nn as nn


class LinearInjectionGate(nn.Module):
    """Zero-initialized linear projection of the forward model's prediction.

    Used on the language substrate. The projection learns to turn the prediction
    into a signal that is useful in the main model's residual stream; the
    injection magnitude grows from zero as training discovers useful structure.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.projection = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        print(f"LinearInjectionGate: "
              f"{sum(p.numel() for p in self.parameters())/1e3:.1f}K parameters "
              f"(d_model={d_model})")

    def forward(self, fwd_pred):
        return self.projection(fwd_pred)

    def injection_norm(self):
        return self.projection.weight.norm().item()


class ContextGatedInjection(nn.Module):
    """Zero-initialized projection with a per-dimension sigmoid gate.

    Used on the grammar substrate. The gate weight is computed from the current
    activations *and* the prediction, so the model can learn where in the stream
    the prediction is worth trusting. Both output layers are zero-initialized,
    so the injection again starts at exactly zero.

    `forward` returns `(injection, gate_weight)`; the gate weight is also used to
    weight the local prediction-error term in the training loss.
    """

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2 * d_model, d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_model))
        self.projection = nn.Linear(d_model, d_model)
        for layer in (self.gate_net[-1], self.projection):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, activations, fwd_pred):
        gw = torch.sigmoid(self.gate_net(torch.cat([activations, fwd_pred], dim=-1)))
        return gw * self.projection(fwd_pred), gw
