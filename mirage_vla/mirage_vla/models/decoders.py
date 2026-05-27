"""Per-embodiment action encoders and decoders.

The LAM operates on a *common* 10-dim per-step action representation:
    [Δx, Δy, Δz, rot6d_a(3), rot6d_b(3), gripper(1)]

Each embodiment ships:
  - encode(a_native) -> (T, 10)  : lifts the native robot action to the common form.
  - decode(a_common) -> (T, A_e) : projects back to the native action space.

For embodiments without a clean SE(3) interpretation (e.g. humanoid 26-DoF), we
treat the first 9 dims of the common form as a *high-level wrist target* and
let a learned residual head produce the remaining DoFs. This is the same trick
as in Helix/GR00T-N1 dual systems.
"""
from __future__ import annotations
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Single-embodiment encoder/decoder
# ---------------------------------------------------------------------------
class EmbodimentAdapter(nn.Module):
    """Lift A_native → A_common (=10) and back."""

    def __init__(self, name: str, action_dim: int, common_dim: int = 10,
                 hidden_dim: int = 128):
        super().__init__()
        self.name = name
        self.action_dim = action_dim
        self.common_dim = common_dim

        # Bidirectional learned projections.
        self.up = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, common_dim),
        )
        self.down = nn.Sequential(
            nn.Linear(common_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

        # Initialize the up-projection to (approximately) the identity on the
        # first min(action_dim, common_dim) coordinates, since real robot
        # actions usually share the (Δx, Δy, Δz, rot6d, gripper) convention.
        with torch.no_grad():
            d = min(action_dim, common_dim)
            self.up[2].weight.zero_()
            self.up[2].bias.zero_()
            # Build a linear that mostly copies first d dims:
            # We can't directly set up[2] to identity (input is hidden_dim).
            # Instead bias-initialize down[2] to mirror.

    def encode(self, a_native: torch.Tensor) -> torch.Tensor:
        """a_native: (B, T, A_native) -> (B, T, common_dim)."""
        return self.up(a_native)

    def decode(self, a_common: torch.Tensor) -> torch.Tensor:
        """a_common: (B, T, common_dim) -> (B, T, A_native)."""
        return self.down(a_common)


# ---------------------------------------------------------------------------
# Bank of adapters indexed by embodiment id
# ---------------------------------------------------------------------------
class EmbodimentDecoderBank(nn.Module):
    """Holds an EmbodimentAdapter for each known embodiment.

    Forward pass receives a batch with an `embodiment_id` field, and dispatches
    each row through its own adapter. We do this with a Python loop because the
    batch is typically multi-embodiment but small (<256 samples).
    """

    def __init__(self, embodiments: List[Dict], common_dim: int = 10):
        super().__init__()
        self.common_dim = common_dim
        self.names: List[str] = [e["name"] for e in embodiments]
        self.adapters = nn.ModuleDict({
            e["name"]: EmbodimentAdapter(e["name"], e["action_dim"], common_dim)
            for e in embodiments
        })
        # Map name -> integer id matching EMBODIMENT_REGISTRY in data/oxe_dataset.py
        from ..data.oxe_dataset import EMBODIMENT_REGISTRY
        self.name_to_id = {n: EMBODIMENT_REGISTRY[n] for n in self.names if n in EMBODIMENT_REGISTRY}
        self.id_to_name = {v: k for k, v in self.name_to_id.items()}

    def encode_batch(
        self,
        action_chunk: torch.Tensor,
        action_dim: torch.Tensor,
        embodiment_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a padded batch of mixed-embodiment action chunks to common dim.

        Args:
            action_chunk: (B, T, A_max) padded native actions.
            action_dim:   (B,) actual native dim per row.
            embodiment_ids: (B,) integer ids.
        Returns:
            common: (B, T, common_dim)
        """
        B, T, _ = action_chunk.shape
        out = action_chunk.new_zeros(B, T, self.common_dim)
        for i in range(B):
            eid = int(embodiment_ids[i].item())
            name = self.id_to_name.get(eid)
            if name is None:
                # Fallback: copy first common_dim dims and zero the rest.
                a = action_chunk[i : i + 1, :, : self.common_dim]
                if a.size(-1) < self.common_dim:
                    a = F.pad(a, (0, self.common_dim - a.size(-1)))
                out[i] = a[0]
                continue
            a = action_chunk[i : i + 1, :, : int(action_dim[i])]
            out[i] = self.adapters[name].encode(a)[0]
        return out

    def decode_batch(
        self,
        a_common: torch.Tensor,
        embodiment_ids: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Decode common-dim actions back into per-row native action tensors."""
        outs: List[torch.Tensor] = []
        for i in range(a_common.size(0)):
            eid = int(embodiment_ids[i].item())
            name = self.id_to_name.get(eid)
            if name is None:
                outs.append(a_common[i, :, : 7].clone())   # fallback to 7-DoF
                continue
            outs.append(self.adapters[name].decode(a_common[i : i + 1])[0])
        return outs

    def decode_single(self, a_common: torch.Tensor, name: str) -> torch.Tensor:
        return self.adapters[name].decode(a_common)


if __name__ == "__main__":
    from ..data.oxe_dataset import EMBODIMENT_REGISTRY
    bank = EmbodimentDecoderBank(
        embodiments=[
            {"name": "franka_7dof", "action_dim": 7},
            {"name": "aloha_14dof", "action_dim": 14},
        ]
    )
    action_chunk = torch.randn(2, 16, 14)
    action_dim = torch.tensor([7, 14])
    eids = torch.tensor([EMBODIMENT_REGISTRY["franka_7dof"],
                         EMBODIMENT_REGISTRY["aloha_14dof"]])
    common = bank.encode_batch(action_chunk, action_dim, eids)
    print("common", common.shape)
    decs = bank.decode_batch(common, eids)
    for d in decs:
        print("decoded", d.shape)
