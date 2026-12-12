"""A compact ACT policy with state tokens and a conditional action-chunk latent."""
import torch
from torch import nn


class ACT(nn.Module):
    def __init__(self, width=96, horizon=8, latent=16, state_dim=10, command_dim=2):
        super().__init__()
        self.horizon = horizon
        self.latent = latent
        self.state = nn.Linear(state_dim, width)
        self.action = nn.Linear(command_dim, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.encoder_pos = nn.Parameter(torch.randn(1, horizon + 3, width) * .02)
        self.condition_pos = nn.Parameter(torch.randn(1, 3, width) * .02)
        self.query = nn.Parameter(torch.randn(1, horizon, width) * .02)
        encoder = nn.TransformerEncoderLayer(width, 4, 3 * width, .10, batch_first=True, norm_first=True)
        decoder = nn.TransformerDecoderLayer(width, 4, 3 * width, .10, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder, 2, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(decoder, 2, nn.LayerNorm(width))
        self.statistics = nn.Linear(width, 2 * latent)
        self.embedding = nn.Linear(latent, width)
        self.head = nn.Linear(width, command_dim)

    def forward(self, states, actions=None, valid=None, latent=None):
        tokens = self.state(states)
        batch = len(states)
        if actions is not None:
            trajectory = torch.cat((self.cls.expand(batch, -1, -1), tokens, self.action(actions)), dim=1)
            padding = torch.cat((torch.zeros((batch, 3), device=states.device, dtype=torch.bool), ~valid), dim=1)
            latent = self.encoder(trajectory + self.encoder_pos, src_key_padding_mask=padding)[:, 0]
            mu, logvar = self.statistics(latent).chunk(2, dim=-1)
            logvar = logvar.clamp(-8, 5)
            z = mu + torch.randn_like(mu) * (logvar * .5).exp()
            # Match deployment, where the demonstration encoder is unavailable.
            z = z * (torch.rand((batch, 1), device=states.device) >= .45)
            kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
        else:
            z = tokens.new_zeros((batch, self.latent)) if latent is None else latent
            kl = None
        memory = torch.cat((tokens, self.embedding(z)[:, None]), dim=1) + self.condition_pos
        decoded = self.decoder(self.query.expand(batch, -1, -1), memory)
        return self.head(decoded), kl


class DirectionalACT(nn.Module):
    """Predict one action chunk per initial motion direction, plus stationary chunks."""

    def __init__(self, width=96, horizon=8):
        super().__init__()
        self.horizon = horizon
        self.state = nn.Sequential(nn.Linear(10, width), nn.LayerNorm(width))
        self.pos = nn.Parameter(torch.randn(1, 2, width) * .02)
        self.query = nn.Parameter(torch.randn(1, horizon, width) * .02)
        layer = nn.TransformerDecoderLayer(width, 4, 3 * width, .10, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 3, nn.LayerNorm(width))
        self.chunks = nn.Linear(width, 18)
        self.mode = nn.Sequential(nn.Linear(width * 2 + width, width), nn.GELU(), nn.Linear(width, 9))

    def all_chunks(self, states):
        context = self.state(states) + self.pos
        sequence = self.decoder(self.query.expand(len(states), -1, -1), context)
        logits = self.mode(torch.cat((context.flatten(1), sequence[:, 0]), dim=-1))
        actions = self.chunks(sequence).reshape(len(states), self.horizon, 9, 2).transpose(1, 2)
        return actions, logits

    def forward(self, states, actions=None, valid=None):
        chunks, logits = self.all_chunks(states)
        if actions is None:
            mode = logits.argmax(1)
            auxiliary = None
        else:
            # Class labels use only training targets. In deployment the network
            # supplies both the direction probabilities and their motion chunks.
            reference = actions[:, :4].mean(1)
            angle = torch.atan2(reference[:, 1], reference[:, 0])
            direction = (torch.round(angle * (4 / torch.pi)).long()) % 8
            mode = torch.where(reference.norm(dim=1) < .06, 8, direction)
            auxiliary = nn.functional.cross_entropy(logits, mode)
        return chunks[torch.arange(len(states), device=states.device), mode], auxiliary
