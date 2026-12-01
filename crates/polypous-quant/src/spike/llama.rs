//! The tensors of a Llama-3-8B `Q4_K_M` GGUF file, computed from the architecture (spike of #129,
//! question 5): no model download.
//!
//! Architecture: 32 layers, hidden 4096, FFN 14336, 32 query heads and 8 KV heads of 128 dims
//! (K/V projections 1024 wide), vocabulary 128256, untied output.
//!
//! Per-tensor types follow llama.cpp's `Q4_K_M` rule (`llama_tensor_get_type`): `Q4_K` by default;
//! `Q6_K` for `output.weight`, and for `attn_v.weight` and `ffn_down.weight` in the layers where
//! `use_more_bits(i, n)` holds (`i < n/8 || i >= 7n/8 || (i - n/8) % 3 == 2`: 16 of 32 layers);
//! norms `F32`; `token_embd.weight` `Q4_K`. Real files can differ in details (an imatrix, other
//! llama.cpp versions, extra metadata tensors such as `rope_freqs`), so the total is an estimate
//! within a few percent of a real file.

/// The GGUF tensor types that occur in a `Q4_K_M` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufType {
    /// 32-bit float.
    F32,
    /// 256 values in 144 bytes.
    Q4K,
    /// 256 values in 210 bytes.
    Q6K,
}

impl GgufType {
    /// Bytes for a row of `n` values (`n` a multiple of the block size).
    pub fn row_bytes(self, n: usize) -> usize {
        match self {
            GgufType::F32 => n * 4,
            GgufType::Q4K => n / 256 * 144,
            GgufType::Q6K => n / 256 * 210,
        }
    }

    /// The GGUF name.
    pub fn name(self) -> &'static str {
        match self {
            GgufType::F32 => "F32",
            GgufType::Q4K => "Q4_K",
            GgufType::Q6K => "Q6_K",
        }
    }
}

/// One tensor of the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// The GGUF tensor name.
    pub name: String,
    /// The type it is stored in.
    pub ty: GgufType,
    /// Rows (1 for vectors).
    pub rows: usize,
    /// Values per row.
    pub cols: usize,
}

impl TensorSpec {
    /// Size of the tensor's data in bytes.
    pub fn bytes(&self) -> usize {
        self.rows * self.ty.row_bytes(self.cols)
    }
}

/// Layers.
pub const LAYERS: usize = 32;
/// Hidden size.
pub const HIDDEN: usize = 4096;
/// FFN size.
pub const FFN: usize = 14336;
/// KV heads × head dim.
pub const KV_WIDTH: usize = 8 * 128;
/// Vocabulary.
pub const VOCAB: usize = 128_256;

fn use_more_bits(layer: usize, layers: usize) -> bool {
    layer < layers / 8
        || layer >= 7 * layers / 8
        || (layer >= layers / 8 && (layer - layers / 8) % 3 == 2)
}

/// Every tensor of Llama-3-8B `Q4_K_M`, in GGUF order.
pub fn llama3_8b_q4_k_m() -> Vec<TensorSpec> {
    let spec = |name: String, ty, rows, cols| TensorSpec {
        name,
        ty,
        rows,
        cols,
    };
    let mut out = vec![spec(
        "token_embd.weight".into(),
        GgufType::Q4K,
        VOCAB,
        HIDDEN,
    )];
    for layer in 0..LAYERS {
        let more = if use_more_bits(layer, LAYERS) {
            GgufType::Q6K
        } else {
            GgufType::Q4K
        };
        let name = |part: &str| format!("blk.{layer}.{part}");
        out.extend([
            spec(name("attn_norm.weight"), GgufType::F32, 1, HIDDEN),
            spec(name("attn_q.weight"), GgufType::Q4K, HIDDEN, HIDDEN),
            spec(name("attn_k.weight"), GgufType::Q4K, KV_WIDTH, HIDDEN),
            spec(name("attn_v.weight"), more, KV_WIDTH, HIDDEN),
            spec(name("attn_output.weight"), GgufType::Q4K, HIDDEN, HIDDEN),
            spec(name("ffn_norm.weight"), GgufType::F32, 1, HIDDEN),
            spec(name("ffn_gate.weight"), GgufType::Q4K, FFN, HIDDEN),
            spec(name("ffn_up.weight"), GgufType::Q4K, FFN, HIDDEN),
            spec(name("ffn_down.weight"), more, HIDDEN, FFN),
        ]);
    }
    out.push(spec("output_norm.weight".into(), GgufType::F32, 1, HIDDEN));
    out.push(spec("output.weight".into(), GgufType::Q6K, VOCAB, HIDDEN));
    out
}

/// KV cache bytes for `positions` positions: K and V, every layer, `KV_WIDTH` values each.
pub fn kv_cache_bytes(positions: usize, value_bytes: usize) -> usize {
    2 * LAYERS * positions * KV_WIDTH * value_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_list_totals() {
        let tensors = llama3_8b_q4_k_m();
        assert_eq!(tensors.len(), 1 + 9 * LAYERS + 2);
        let q6_layers = (0..LAYERS).filter(|&l| use_more_bits(l, LAYERS)).count();
        assert_eq!(q6_layers, 16);
        let output = tensors.last().expect("output.weight");
        // 128256 rows × 16 blocks × 210 bytes.
        assert_eq!(output.bytes(), 430_940_160);
        let largest = tensors.iter().map(TensorSpec::bytes).max();
        assert_eq!(largest, Some(output.bytes()));
        let total: usize = tensors.iter().map(TensorSpec::bytes).sum();
        // 4.58 GiB; real Llama-3-8B Q4_K_M files are about 4.9 GB (4.6 GiB).
        assert_eq!(total, 4_912_898_048);
    }
}
