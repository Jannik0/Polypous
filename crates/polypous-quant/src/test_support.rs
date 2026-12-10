//! Helpers of the unit tests.

/// SplitMix64: a small seeded generator, so the fuzz-style tests are reproducible.
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `0..bound` (`bound > 0`).
    pub(crate) fn below(&mut self, bound: usize) -> usize {
        (self.next_u64() % bound as u64) as usize
    }

    pub(crate) fn fill(&mut self, bytes: &mut [u8]) {
        for chunk in bytes.chunks_mut(8) {
            let word = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }

    /// A float in `[-1, 1)`.
    pub(crate) fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Random blocks of `format` with normal f16 scales (so the values are finite): random bytes,
/// then every f16 scale field set to a random normal value of moderate size.
pub(crate) fn finite_blocks(
    format: crate::QuantFormat,
    blocks: usize,
    rng: &mut SplitMix64,
) -> Vec<u8> {
    use crate::QuantFormat;
    let size = format.block_bytes();
    let mut bytes = vec![0u8; size * blocks];
    rng.fill(&mut bytes);
    // Scale offsets per format (quantization.md §2.1).
    let offsets: &[usize] = match format {
        QuantFormat::Q8_0 => &[0],
        QuantFormat::Q4_K | QuantFormat::Q5_K => &[0, 2],
        QuantFormat::Q6_K => &[208],
    };
    for block in bytes.chunks_exact_mut(size) {
        for &at in offsets {
            // Exponent 10–17 (2^-5 … 2^2), random sign and mantissa.
            let exp = 10 + rng.below(8) as u16;
            let bits = (exp << 10) | (rng.next_u64() as u16 & 0x83ff);
            block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
        }
    }
    bytes
}

/// Thread pools of 1, 2, 3 and 4 threads, built once (quantization.md §5.2: results are
/// bit-identical across thread counts).
pub(crate) fn pools() -> &'static [(usize, rayon::ThreadPool)] {
    static POOLS: std::sync::OnceLock<Vec<(usize, rayon::ThreadPool)>> = std::sync::OnceLock::new();
    POOLS.get_or_init(|| {
        (1..=4)
            .map(|threads| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("thread pool");
                (threads, pool)
            })
            .collect()
    })
}

/// Runs `f` in each pool of [`pools`] with one unit of work per task (so every call with more
/// than one output row is split), returning each pool's thread count and result.
pub(crate) fn on_every_pool<T: Send>(f: impl Fn() -> T + Sync) -> Vec<(usize, T)> {
    pools()
        .iter()
        .map(|(threads, pool)| (*threads, pool.install(|| crate::cpu::with_task_work(1, &f))))
        .collect()
}

/// Bit equality with any NaN matching any NaN.
pub(crate) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
}
