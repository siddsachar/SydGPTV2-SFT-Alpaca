import torch
import torch.nn as nn

class FlashAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, dropout=0.1):
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must be divisible by num_heads"
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.out_proj = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        batch_size, seq_length, _ = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_length, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv
        dropout = 0.0 if not self.training else self.dropout
        context_vectors = torch.nn.functional.scaled_dot_product_attention(queries, keys, values, attn_mask = None, dropout_p = dropout, is_causal = True)
        context_vectors = context_vectors.transpose(1, 2).contiguous().view(batch_size, seq_length, self.embedding_dim)
        context_vectors = self.out_proj(context_vectors)
        return context_vectors
        
       