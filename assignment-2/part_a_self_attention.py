"""
Assignment 2 - Part A: Self-Attention From Scratch
Implements a minimal self-attention mechanism (single-head and multi-head)
for a single sentence, with visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================================
# Step 1: Define the sentence and tokenize
# ============================================================
sentence = "Darth Vader is the villain"
tokens = sentence.split()
num_tokens = len(tokens)
print("=" * 60)
print("PART A: Self-Attention From Scratch")
print("=" * 60)
print(f"\nSentence: \"{sentence}\"")
print(f"Tokens: {tokens}")
print(f"Number of tokens: {num_tokens}")

# ============================================================
# Step 2: Create simple word embeddings (random, fixed)
# ============================================================
np.random.seed(42)
embed_dim = 4  # Small embedding dimension

# Random embeddings for each token
embeddings = np.random.randn(num_tokens, embed_dim)

print(f"\nEmbedding dimension: {embed_dim}")
print("\nWord Embeddings:")
for i, token in enumerate(tokens):
    print(f"  '{token}': {embeddings[i].round(4)}")

# ============================================================
# SINGLE-HEAD SELF-ATTENTION
# ============================================================
print("\n" + "=" * 60)
print("SINGLE-HEAD SELF-ATTENTION")
print("=" * 60)

# Step 3: Define Query, Key, Value weight matrices
d_k = 3  # Dimension of query/key/value vectors

W_q = np.random.randn(embed_dim, d_k)
W_k = np.random.randn(embed_dim, d_k)
W_v = np.random.randn(embed_dim, d_k)

print(f"\nQuery/Key/Value dimension (d_k): {d_k}")
print(f"W_q shape: {W_q.shape}, W_k shape: {W_k.shape}, W_v shape: {W_v.shape}")

# Step 4: Compute Q, K, V matrices
Q = embeddings @ W_q
K = embeddings @ W_k
V = embeddings @ W_v

print("\nQuery vectors (Q = X @ W_q):")
for i, token in enumerate(tokens):
    print(f"  '{token}': {Q[i].round(4)}")

print("\nKey vectors (K = X @ W_k):")
for i, token in enumerate(tokens):
    print(f"  '{token}': {K[i].round(4)}")

print("\nValue vectors (V = X @ W_v):")
for i, token in enumerate(tokens):
    print(f"  '{token}': {V[i].round(4)}")

# Step 5: Compute attention scores
scores = Q @ K.T
print(f"\nRaw Attention Scores (Q @ K^T), shape {scores.shape}:")
print(f"{np.array2string(scores, precision=4, suppress_small=True)}")

# Step 6: Scale the scores
scaled_scores = scores / np.sqrt(d_k)
print(f"\nScaled Attention Scores (divided by sqrt({d_k}) = {np.sqrt(d_k):.4f}):")
print(f"{np.array2string(scaled_scores, precision=4, suppress_small=True)}")

# Step 7: Apply softmax
def softmax(x):
    """Compute softmax row-wise."""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

attention_weights = softmax(scaled_scores)

print("\nAttention Weights (after softmax):")
print(f"{np.array2string(attention_weights, precision=4, suppress_small=True)}")

print("\nAttention Analysis (which token does each token attend to most?):")
for i, token in enumerate(tokens):
    max_idx = np.argmax(attention_weights[i])
    print(f"  '{token}' -> '{tokens[max_idx]}' (weight={attention_weights[i][max_idx]:.4f})")

print("\nRow sums (should all be 1.0):")
for i, token in enumerate(tokens):
    print(f"  '{token}': {attention_weights[i].sum():.6f}")

# Step 8: Compute context vectors
context = attention_weights @ V

print("\nContext Vectors (Attention_Weights @ V):")
for i, token in enumerate(tokens):
    print(f"  '{token}': {context[i].round(4)}")

# ============================================================
# MULTI-HEAD SELF-ATTENTION
# ============================================================
print("\n" + "=" * 60)
print("MULTI-HEAD SELF-ATTENTION")
print("=" * 60)

num_heads = 2
d_head = 2  # Each head has smaller dimension

print(f"\nNumber of heads: {num_heads}")
print(f"Dimension per head: {d_head}")
print(f"Total dimension: {num_heads * d_head} (vs single-head d_k={d_k})")

multi_head_weights = []
multi_head_contexts = []

for h in range(num_heads):
    print(f"\n--- Head {h+1} ---")
    W_q_h = np.random.randn(embed_dim, d_head)
    W_k_h = np.random.randn(embed_dim, d_head)
    W_v_h = np.random.randn(embed_dim, d_head)

    Q_h = embeddings @ W_q_h
    K_h = embeddings @ W_k_h
    V_h = embeddings @ W_v_h

    scores_h = Q_h @ K_h.T
    scaled_h = scores_h / np.sqrt(d_head)
    attn_h = softmax(scaled_h)

    context_h = attn_h @ V_h

    multi_head_weights.append(attn_h)
    multi_head_contexts.append(context_h)

    print(f"Attention Weights (Head {h+1}):")
    print(f"{np.array2string(attn_h, precision=4, suppress_small=True)}")

    print(f"\nHead {h+1} - Each token attends most to:")
    for i, token in enumerate(tokens):
        max_idx = np.argmax(attn_h[i])
        print(f"  '{token}' -> '{tokens[max_idx]}' (weight={attn_h[i][max_idx]:.4f})")

# Concatenate multi-head outputs
concat_context = np.concatenate(multi_head_contexts, axis=-1)

# Project back with output weight matrix
W_o = np.random.randn(num_heads * d_head, d_k)
multi_head_output = concat_context @ W_o

print(f"\nConcatenated multi-head context shape: {concat_context.shape}")
print(f"Output projection W_o shape: {W_o.shape}")
print(f"Final multi-head output shape: {multi_head_output.shape}")

print("\nMulti-Head Output (after concatenation + projection):")
for i, token in enumerate(tokens):
    print(f"  '{token}': {multi_head_output[i].round(4)}")

# ============================================================
# VISUALIZATION
# ============================================================
fig = plt.figure(figsize=(18, 10))
gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.35)

# 1. Single-head attention heatmap
ax1 = fig.add_subplot(gs[0, 0])
im1 = ax1.imshow(attention_weights, cmap='Blues', vmin=0, vmax=1)
ax1.set_xticks(range(num_tokens))
ax1.set_yticks(range(num_tokens))
ax1.set_xticklabels(tokens, fontsize=9, rotation=30)
ax1.set_yticklabels(tokens, fontsize=9)
ax1.set_xlabel("Key", fontsize=10)
ax1.set_ylabel("Query", fontsize=10)
ax1.set_title("Single-Head Attention", fontsize=12, fontweight='bold')
for i in range(num_tokens):
    for j in range(num_tokens):
        color = 'white' if attention_weights[i, j] > 0.5 else 'black'
        ax1.text(j, i, f'{attention_weights[i, j]:.2f}',
                 ha='center', va='center', fontsize=8, color=color)
plt.colorbar(im1, ax=ax1, shrink=0.8)

# 2. Multi-head attention heatmaps
for h in range(num_heads):
    ax = fig.add_subplot(gs[0, h + 1])
    im = ax.imshow(multi_head_weights[h], cmap='Reds' if h == 0 else 'Greens', vmin=0, vmax=1)
    ax.set_xticks(range(num_tokens))
    ax.set_yticks(range(num_tokens))
    ax.set_xticklabels(tokens, fontsize=9, rotation=30)
    ax.set_yticklabels(tokens, fontsize=9)
    ax.set_xlabel("Key", fontsize=10)
    ax.set_ylabel("Query", fontsize=10)
    ax.set_title(f"Multi-Head: Head {h+1}", fontsize=12, fontweight='bold')
    for i in range(num_tokens):
        for j in range(num_tokens):
            color = 'white' if multi_head_weights[h][i, j] > 0.5 else 'black'
            ax.text(j, i, f'{multi_head_weights[h][i, j]:.2f}',
                    ha='center', va='center', fontsize=8, color=color)
    plt.colorbar(im, ax=ax, shrink=0.8)

# 3. Bar chart - attention distribution per query (single-head)
ax4 = fig.add_subplot(gs[1, 0:2])
x = np.arange(num_tokens)
width = 0.15
colors = plt.cm.Set2(np.linspace(0, 1, num_tokens))
for i, token in enumerate(tokens):
    ax4.bar(x + i * width, attention_weights[i], width,
            label=f"'{token}'", color=colors[i])
ax4.set_xticks(x + width * (num_tokens - 1) / 2)
ax4.set_xticklabels(tokens, fontsize=10)
ax4.set_xlabel("Key Tokens", fontsize=11)
ax4.set_ylabel("Attention Weight", fontsize=11)
ax4.set_title("Single-Head: Attention Distribution per Query", fontsize=12, fontweight='bold')
ax4.legend(fontsize=8, title="Query", loc='upper right')
ax4.set_ylim(0, 1)

# 4. Comparison: Head 1 vs Head 2 for a specific token
ax5 = fig.add_subplot(gs[1, 2])
focus_token_idx = 4  # "villain"
bar_width = 0.35
x_pos = np.arange(num_tokens)
ax5.bar(x_pos - bar_width/2, multi_head_weights[0][focus_token_idx], bar_width,
        label='Head 1', color='salmon')
ax5.bar(x_pos + bar_width/2, multi_head_weights[1][focus_token_idx], bar_width,
        label='Head 2', color='lightgreen')
ax5.set_xticks(x_pos)
ax5.set_xticklabels(tokens, fontsize=9, rotation=30)
ax5.set_ylabel("Attention Weight", fontsize=10)
ax5.set_title(f"Multi-Head: '{tokens[focus_token_idx]}' Attends To", fontsize=12, fontweight='bold')
ax5.legend(fontsize=9)
ax5.set_ylim(0, 1)

plt.savefig("part_a_attention_visualization.png", dpi=150, bbox_inches='tight')
plt.show()
print("\nVisualization saved as 'part_a_attention_visualization.png'")

# ============================================================
# Summary
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY FOR REPORT")
print("=" * 60)
print("""
SELF-ATTENTION MECHANISM - Step by Step:
1. Tokenized the sentence into 5 word tokens
2. Created random embeddings of dimension 4 for each token
3. Defined random weight matrices W_q, W_k, W_v (4x3)
4. Computed Q, K, V by multiplying embeddings with weight matrices
5. Computed raw attention scores: Q @ K^T (5x5 matrix)
6. Scaled scores by 1/sqrt(d_k) to stabilize gradients
7. Applied softmax row-wise to get attention weights (probabilities)
8. Computed context vectors as weighted sum of value vectors

MULTI-HEAD ATTENTION - Why it matters:
- Each head uses separate W_q, W_k, W_v matrices (smaller dimension)
- Different heads can learn to attend to different relationships
  (e.g., Head 1 might capture syntactic relations, Head 2 semantic ones)
- Outputs are concatenated and projected back to the original dimension
- This provides richer representations than a single attention head

KEY OBSERVATIONS:
- Without training, attention patterns are random (as expected)
- With training, the model would learn meaningful attention:
  e.g., 'villain' attending strongly to 'Vader' and 'Darth'
- Softmax ensures weights are a valid probability distribution (sum to 1)
- Scaling by 1/sqrt(d_k) prevents dot products from becoming too large,
  which would push softmax into regions with tiny gradients
- Self-attention has O(n^2) complexity in sequence length, which is why
  it replaces recurrence: it can model ALL pairwise relationships in
  a single step, unlike RNNs which process sequentially
""")
