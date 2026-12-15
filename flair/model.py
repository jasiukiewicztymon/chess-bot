"""Le petit réseau « brouillon » : une tour résiduelle avec 4 têtes.

  policy      -> quels coups regarder (le flair)
  value       -> gain / nulle / perte pour le camp qui joue
  only_move   -> tête auxiliaire : « un seul coup tient-il la position ? » (tactique)
  king_danger -> tête auxiliaire : « mon roi est-il en danger ? »

Les têtes auxiliaires servent à deux choses : elles forcent le réseau à
apprendre ces concepts pendant l'entraînement (l'astuce de KataGo), et la
tête only_move sert ensuite de signal « position critique » pour décider
quand appeler le gros modèle (Kev) et quand calculer plus.
"""
import torch
from torch import nn

from .encode import N_PLANES, N_POLICY, N_THREAT


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        # squeeze-excitation : le bloc peut pondérer ses canaux selon toute la position
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, ch // 4), nn.ReLU(), nn.Linear(ch // 4, ch), nn.Sigmoid())

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        y = y * self.se(y)[:, :, None, None]
        return torch.relu(x + y)


class FlairNet(nn.Module):
    """threat=True : 7 plans d'entrée de plus (expert « menace et captures »).
    buckets=K : K sorties value/aux selon le matériel restant (expert « phase de jeu », comme NNUE)."""

    def __init__(self, blocks: int = 6, channels: int = 64, threat: bool = False, buckets: int = 1):
        super().__init__()
        self.config = {"blocks": blocks, "channels": channels, "threat": threat, "buckets": buckets}
        self.threat, self.buckets = threat, buckets
        in_planes = N_PLANES + (N_THREAT if threat else 0)
        self.stem = nn.Sequential(nn.Conv2d(in_planes, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.tower = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        # policy « attention » (comme Leela) : chaque case de départ « regarde » chaque case d'arrivée.
        # 64x64 logits pour quelques milliers de paramètres au lieu de millions.
        self.p_from = nn.Conv2d(channels, 32, 1)
        self.p_to = nn.Conv2d(channels, 32, 1)
        self.p_under = nn.Sequential(nn.Conv2d(channels, 4, 1), nn.Flatten(), nn.Linear(4 * 64, N_POLICY - 4096))
        self.trunk = nn.Sequential(nn.Conv2d(channels, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 64, 128), nn.ReLU(), nn.Dropout(0.3))
        self.value = nn.Linear(128, 3 * buckets)
        self.aux = nn.Linear(128, 2 * buckets)

    def forward(self, x):
        h = self.tower(self.stem(x))
        t = self.trunk(h)
        q = self.p_from(h).flatten(2)  # (B, 32, 64)
        k = self.p_to(h).flatten(2)
        # (B, 64, 64) puis (B, 4096) : index = départ*64 + arrivée. bmm plutôt qu'einsum : même calcul,
        # mais converti proprement vers Core ML (Neural Engine).
        moves = torch.bmm(q.transpose(1, 2), k).flatten(1) / 32 ** 0.5
        policy = torch.cat([moves, self.p_under(h)], dim=1)
        v, a = self.value(t), self.aux(t)
        if self.buckets > 1:
            # phase de jeu d'après le nombre de pièces (32 au départ) : 0 = ouverture ... buckets-1 = finale
            pieces = x[:, :12].sum(dim=(1, 2, 3))
            k = ((32 - pieces).clamp(min=0) * self.buckets / 30).long().clamp(max=self.buckets - 1)
            v = v.view(-1, self.buckets, 3)[torch.arange(len(k), device=k.device), k]
            a = a.view(-1, self.buckets, 2)[torch.arange(len(k), device=k.device), k]
        return policy, v, a


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save(model: FlairNet, path: str, extra: dict | None = None):
    torch.save({"config": model.config, "state": model.state_dict(), **(extra or {})}, path)


def load(path: str, device="cpu") -> FlairNet:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = FlairNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model
