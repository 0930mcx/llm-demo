from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.video.mvit import PositionalEncoding


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0).to(x.dtype)


class RoPEPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.inv_freq = 1.0 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x.shape: [B, T, C]
        B, T, C = x.shape
        device = x.device

        # Create position indices
        position = torch.arange(T, device=device).unsqueeze(1)  # [T, 1]
        sinusoidal = position * self.inv_freq.to(device)  # [T, C/2]
        pos_enc = torch.cat([sinusoidal.sin(), sinusoidal.cos()], dim=-1)  # [T, C]
        pos_enc = pos_enc.unsqueeze(0).repeat(B, 1, 1)  # [B, T, C]

        return x + pos_enc


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, attn_mask: Optional[torch.Tensor] = None, key_padding_mask: Optional[torch.Tensor] = None):
        B, Tq, C = q.shape
        Tk = k.size(1)
        q = self.q_proj(q).view(B, Tq, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).view(B, Tk, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).view(B, Tk, self.nhead, self.head_dim).transpose(1, 2)

        attn_logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_logits = attn_logits.masked_fill(attn_mask, float('-inf'))
            else:
                attn_logits = attn_logits + attn_mask

        if key_padding_mask is not None:
            invalid = ~key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_logits = attn_logits.masked_fill(invalid, float('-inf'))

        attn = F.softmax(attn_logits, dim=-1)
        attn = self.dropout(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, Tq, C)
        return self.o_proj(out), attn

class PositionwiseFFN(nn.Module):
    def __init__(self, d_model: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dim_ff)
        self.fc2 = nn.Linear(dim_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFFN(d_model, dim_ff, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, src_key_padding_mask=None):
        h, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x),
                              attn_mask=None, key_padding_mask=src_key_padding_mask)
        x = x + self.drop1(h)
        h = self.ffn(self.norm2(x))
        x = x + self.drop2(h)
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout=0.1, skip_connection=False, multi_head=True, LN=True):
        super().__init__()
        self.skip_connection = skip_connection
        if multi_head:
            self.attn = MultiHeadAttention(d_model, nhead, dropout)
            self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        else:
            self.attn = SingleHeadAttention(d_model, dropout)
            self.cross_attn = SingleHeadAttention(d_model, dropout)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)

        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

        if LN:
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.norm3 = nn.LayerNorm(d_model)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
            self.norm3 = nn.Identity()
        self.ffn = PositionwiseFFN(d_model, dim_ff, dropout)
        self.drop3 = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        if not self.skip_connection:
            h, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x),
                                  attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
            x = x + self.drop1(h)
            h, _ = self.cross_attn(self.norm2(x), memory, memory,
                                   attn_mask=None, key_padding_mask=memory_key_padding_mask)
            x = x + self.drop2(h)
            h = self.ffn(self.norm3(x))
            x = x + self.drop3(h)
        else:
            h, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x),
                                  attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
            x = self.drop1(h)
            h, _ = self.cross_attn(self.norm2(x), memory, memory,
                                   attn_mask=None, key_padding_mask=memory_key_padding_mask)
            x = self.drop2(h)
            h = self.ffn(self.norm3(x))
            x = self.drop3(h)
        return x

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.emb(x)

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_ff, dropout=0.1, max_len=2048, use_pos_enc=True, skip_connection=False, multi_head=True,LN=True):
        super().__init__()
        self.tok = TokenEmbedding(vocab_size, d_model)
        if use_pos_enc=="rope":
            self.pos_enc = RoPEPositionalEncoding(d_model, max_len)
        elif use_pos_enc=="sin":
            self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len) if use_pos_enc else None
        else:
            self.pos_enc = None
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, nhead, dim_ff, dropout, skip_connection, multi_head, LN) for _ in range(num_layers)
        ])
        if LN:
            self.norm = nn.LayerNorm(d_model)
        else:
            self.norm = nn.Identity()
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x, lengths=None):
        B, T = x.shape
        h = self.tok(x)  # Embedding layer output
        if self.pos_enc is not None:
            h = self.pos_enc(h)  # Add positional encoding

        device = x.device
        mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)  # Causal mask
        key_padding_mask = None
        if lengths is not None:
            key_padding_mask = (torch.arange(T, device=device).unsqueeze(0) < lengths.unsqueeze(1))  # Padding mask

        # Pass through each decoder layer
        for layer in self.layers:
            h = layer(h, memory=h, tgt_mask=mask, tgt_key_padding_mask=key_padding_mask, memory_key_padding_mask=None)

        h = self.norm(h)  # Layer normalization
        logits = self.lm_head(h)  # Final linear projection
        return logits


class SingleHeadAttention(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        # 输入和输出的线性变换
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # dropout层
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, attn_mask: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None):
        B, Tq, C = q.shape  # B: batch size, Tq: query sequence length, C: model dimension
        Tk = k.size(1)  # Tk: key sequence length

        # 对 q, k, v 进行线性变换
        q = self.q_proj(q)  # (B, Tq, C)
        k = self.k_proj(k)  # (B, Tk, C)
        v = self.v_proj(v)  # (B, Tk, C)

        # 计算注意力得分
        attn_logits = (q @ k.transpose(-2, -1)) / math.sqrt(C)

        # 应用attn_mask
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_logits = attn_logits.masked_fill(attn_mask, float('-inf'))
            else:
                attn_logits = attn_logits + attn_mask

        # 应用key_padding_mask
        if key_padding_mask is not None:
            invalid = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Tk)
            attn_logits = attn_logits.masked_fill(invalid, float('-inf'))

        # 计算注意力权重
        attn = F.softmax(attn_logits, dim=-1)
        attn = self.dropout(attn)

        # 计算最终的输出
        out = attn @ v  # (B, Tq, C)

        # 线性变换输出
        out = self.o_proj(out)  # (B, Tq, C)
        return out, attn
@torch.inference_mode()
def generate_greedy_lm(model: TransformerLM, prefix: torch.Tensor, max_new_tokens: int, eos_id: Optional[int] = None):
    model.eval()
    out = prefix.clone()
    device = prefix.device
    max_ctx = 2048
    for _ in range(max_new_tokens):
        ctx = out[:, -max_ctx:]
        logits = model(ctx)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        out = torch.cat([out, next_token], dim=1)
        if eos_id is not None and (next_token.item() == eos_id):
            break
    return out
