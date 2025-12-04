import torch
import torch.nn as nn
import torch.nn.functional as F

from src.schemas.types import Batch


class SalaryPredictor(nn.Module):
    def __init__(
        self,
        n_tokens: int,
        n_cat_features: int,
        hid_size: int = 64,
        emb_size: int = 32,
        conv_channels: int = 64,
        kernel_size: int = 5
    ):
        super().__init__()

        # Title & Description encoders
        self.title_emb = nn.Embedding(n_tokens, emb_size, padding_idx=0)
        self.desc_emb = nn.Embedding(n_tokens, emb_size, padding_idx=0)

        self.title_conv = nn.Conv1d(emb_size, conv_channels, kernel_size)
        self.desc_conv = nn.Conv1d(emb_size, conv_channels, kernel_size)

        # Categorical encoder
        self.cat_encoder = nn.Sequential(
            nn.Linear(n_cat_features, hid_size),
            nn.ReLU()
        )

        # Final fully connected head
        concat_size = conv_channels + conv_channels + hid_size

        self.mlp = nn.Sequential(
            nn.Linear(concat_size, hid_size),
            nn.ReLU(),
            nn.Linear(hid_size, 1)
        )

    def encode_text(self, emb_layer, conv_layer, seq):
        """
        emb → conv → global max pool
        seq: LongTensor [batch, seq_len]
        """
        x = emb_layer(seq)            # [B, L, emb]
        x = x.transpose(1, 2)         # [B, emb, L]
        x = conv_layer(x)             # [B, C, L']
        x = F.relu(x)
        x = torch.max(x, dim=2)[0]    # global max pool → [B, C]
        return x

    def forward(self, batch: Batch):
        """
        batch must contain:
        batch["title"]      → padded sequences [B, L1]
        batch["description"]→ padded sequences [B, L2]
        batch["categories"] → one-hot or multi-hot vector [B, n_cat_features]
        """

        # Text encoders
        title_vec = self.encode_text(
            self.title_emb, self.title_conv, batch["Title"])
        desc_vec = self.encode_text(
            self.desc_emb, self.desc_conv, batch["FullDescription"])

        # Categorical encoder
        cat_vec = self.cat_encoder(batch["Categorical"].float())

        # Combine all branches
        concat = torch.cat([title_vec, desc_vec, cat_vec], dim=1)

        # Predict log1p(salary)
        out = self.mlp(concat)
        return out.squeeze(1)
