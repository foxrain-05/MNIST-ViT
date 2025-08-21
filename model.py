import torch


class PatchEmbedding(torch.nn.Module):
    def __init__(self, patch_size, in_channels=1, embed_dim=64):
        super().__init__()
        self.patch_size = patch_size
        self.projection = torch.nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # (B, C, H, W) -> (B, E, H/P, W/P)
        x = self.projection(x)
        # (B, E, H/P, W/P) -> (B, E, (H/P) * (W/P))
        x = x.flatten(2).transpose(1, 2)

        return x


class VisionTransformer(torch.nn.Module):
    def __init__(self, patch_size=4, emb_size=64, img_size=28, depth=4, n_classes=10):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.patch_embedding = PatchEmbedding(patch_size, 1, emb_size)

        self.cls_token = torch.nn.Parameter(torch.randn(1, 1, emb_size))
        self.pos_embedding = torch.nn.Parameter(torch.randn(1, num_patches + 1, emb_size))

        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=emb_size, nhead=4, batch_first=True)
        self.transformer_encoder = torch.nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.mlp_head = torch.nn.Sequential(
            torch.nn.LayerNorm(emb_size),
            torch.nn.Linear(emb_size, n_classes),
        )

    def forward(self, x):
        x = self.patch_embedding(x)
        B, N, _ = x.shape

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(N + 1)]

        x = self.transformer_encoder(x)

        cls_token_final = x[:, 0]
        x = self.mlp_head(cls_token_final)

        return x
