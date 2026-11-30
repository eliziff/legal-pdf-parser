//! Pure-Rust inference for Detect-Order-Construct (`doc.safetensors`): row-wise INT8 linear layers,
//! block-local spatial RoPE self-attention, stylesheet template encoding, Order pair scoring, and
//! Construct tree node encoding.

use super::tensors::Tensor;
use std::collections::HashMap;

/// Model architecture hyperparameters and runtime decoding tables stored in `doc.safetensors` metadata.
#[derive(serde::Deserialize)]
pub struct Meta {
    pub width: usize,
    pub text_dim: usize,
    pub text_parts: usize,
    pub d: usize,
    pub classes: usize,
    pub row_width: usize,
    pub line_window: usize,
    pub line_far: [f32; 2],
    pub line_block: usize,
    pub order_block: usize,
    pub link_dim: usize,
    pub order_window: usize,
    pub order_link_dim: usize,
    #[serde(default)]
    pub order_far: HashMap<String, f32>,
    pub normalize: bool,
    pub vocab_size: usize,
    pub unknown: usize,
    #[serde(default)]
    pub tok_seq_dim: usize,
    #[serde(default)]
    pub page_layers: usize,
    #[serde(default)]
    pub order_doc_ctx: bool,
    #[serde(default)]
    pub order_global_layers: usize,
    #[serde(default)]
    pub order_geom: bool,
    #[serde(default)]
    pub order_d: usize,
    #[serde(default)]
    pub has_role_crf: bool,
    pub trees: HashMap<String, super::trees::Tables>,
}

impl Meta {
    pub fn order_d(&self) -> usize {
        if self.order_d > 0 {
            self.order_d
        } else {
            self.d
        }
    }
}

/// Outputs of Detect + Templates + spatial line-pair scoring for one document.
pub struct DetectOut {
    pub states: Vec<f32>,
    pub role: Vec<f32>,
    pub flags: Vec<f32>,
    pub succ_q: Vec<f32>,
    pub succ_k: Vec<f32>,
    pub pred_q: Vec<f32>,
    pub pred_k: Vec<f32>,
    pub table_col: Vec<f32>,
    pub speaker: Vec<f32>,
}

/// Outputs of Order for one document (`padded` region rows).
pub struct OrderOut {
    pub regions: Vec<f32>,
    pub goes_on_q: Vec<f32>,
    pub goes_on_k: Vec<f32>,
    pub goes_on_r: Vec<f32>,
    pub note_of_q: Vec<f32>,
    pub note_of_k: Vec<f32>,
    pub note_of_r: Vec<f32>,
    pub order_q: Vec<f32>,
    pub order_k: Vec<f32>,
    pub order_r: Vec<f32>,
    pub region_logits: Vec<f32>,
    pub region_start: Vec<f32>,
    pub region_doc_kind: Vec<f32>,
}

/// Outputs of Construct (`headings` or `bodies`) for `h` nodes.
pub struct ConstructOut {
    pub parent_q: Vec<f32>,
    pub parent_k: Vec<f32>,
    pub sibling_q: Vec<f32>,
    pub sibling_k: Vec<f32>,
    pub gap: Vec<f32>,
}

enum LinearWeights {
    /// Weights packed as `[out_pad / 16, inp, 16]` with zero padding in `out..out_pad`.
    F32(Vec<f32>),
    /// INT8 weights packed as `[out_pad / 16, inp_pad4 / 4, 16, 4]` for VEX AVX-VNNI `_mm256_dpbusd_avx_epi32`.
    #[cfg(target_arch = "x86_64")]
    Vnni {
        inp_pad4: usize,
        w_q: Vec<i8>,
        w_s: Vec<f32>,
        w_zp: Vec<i32>,
    },
}

struct Linear {
    out: usize,
    out_pad: usize,
    inp: usize,
    weights: LinearWeights,
    /// Bias padded to `out_pad` (zeros when absent).
    b: Vec<f32>,
}

struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Embedding {
    rows: usize,
    dim: usize,
    w: Vec<f32>,
}

struct TransformerLayer {
    heads: usize,
    head_dim: usize,
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    out: Linear,
    q_norm: LayerNorm,
    k_norm: LayerNorm,
    feed0: Linear,
    feed2: Linear,
    spatial_bias: Option<Linear>,
}

struct TokenSeqNet {
    hidden: usize,
    heads: usize,
    proj: Linear,
    conv3_w: Vec<f32>,
    conv3_b: Vec<f32>,
    conv5_w: Vec<f32>,
    conv5_b: Vec<f32>,
    pw: Linear,
    attn: Linear,
    out_ln: LayerNorm,
    out_lin: Linear,
}

struct DetectNet {
    text0: Linear,
    text2: LayerNorm,
    tok_seq: Option<TokenSeqNet>,
    pos0: Linear,
    pos2: Linear,
    pos4: LayerNorm,
    look0: Linear,
    look2: LayerNorm,
    anchor: Embedding,
    decided0: Linear,
    decided2: LayerNorm,
    fuse: Linear,
    pre: Vec<TransformerLayer>,
    post: Vec<TransformerLayer>,
    trans_geom0: Linear,
    trans_geom2: Linear,
    trans_fuse0: LayerNorm,
    trans_fuse1: Linear,
    trans_fuse3: Linear,
    succ_q: Linear,
    succ_k: Linear,
    succ_r0: Linear,
    succ_r2: Linear,
    pred_q: Linear,
    pred_k: Linear,
    pred_r0: Linear,
    pred_r2: Linear,
    role: Linear,
    role_crf: Option<Vec<f32>>,
    role_crf_start: Option<Vec<f32>>,
    flags: Linear,
    table_col: Linear,
    speaker: Linear,
}

struct TemplatesNet {
    row0: Linear,
    row2: LayerNorm,
    pool: Linear,
    encoder: Vec<TransformerLayer>,
    back0: Linear,
    back1: LayerNorm,
}

struct PagesNet {
    in_proj0: Linear,
    in_proj2: LayerNorm,
    encoder: Vec<TransformerLayer>,
    back0: LayerNorm,
    back1: Linear,
}

struct DocCtxNet {
    ln0: LayerNorm,
    lin1: Linear,
    lin3: Linear,
}

struct GlobalBlocksNet {
    in_ln0: LayerNorm,
    in_lin1: Linear,
    in_lin3: Linear,
    encoder: Vec<TransformerLayer>,
    back_ln0: LayerNorm,
    back_lin1: Linear,
}

struct PairHeadNet {
    q: Linear,
    k: Linear,
    r0: Linear,
    r2: Linear,
    link_dim: usize,
    far: f32,
}

struct OrderNet {
    pool0: Linear,
    pool2: Linear,
    role0: Embedding,
    role2: LayerNorm,
    fuse: Linear,
    geom: Option<Linear>,
    encoder: Vec<TransformerLayer>,
    doc_ctx: Option<DocCtxNet>,
    global_blocks: Option<GlobalBlocksNet>,
    goes_on: PairHeadNet,
    note_of: PairHeadNet,
    successor: PairHeadNet,
    role_head: Linear,
    start_head: Linear,
    doc_kind_head: Linear,
}

pub struct ConstructNet {
    in_proj: Option<Linear>,
    node_role: Embedding,
    node_fam: Embedding,
    node_geom: Linear,
    enclosing: Linear,
    opener_proj: Linear,
    layers: Vec<TransformerLayer>,
    attn_bias: Option<Embedding>,
    parent_q: Linear,
    parent_k: Linear,
    sibling_q: Linear,
    sibling_k: Linear,
    gap: Linear,
}

/// Complete DOC neural network loaded in memory.
pub struct Net {
    detect: DetectNet,
    templates: TemplatesNet,
    pages: Option<PagesNet>,
    order: OrderNet,
    pub headings: ConstructNet,
    pub bodies: ConstructNet,
}

fn req<'a>(tensors: &'a HashMap<String, Tensor>, name: &str) -> Result<&'a Tensor, String> {
    tensors
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))
}

impl Linear {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let wq = req(tensors, &format!("{prefix}.w_q"))?;
        let ws = req(tensors, &format!("{prefix}.w_s"))?;
        if wq.dtype != "I8" || wq.shape.len() != 2 {
            return Err(format!("{prefix}.w_q: expected 2D I8 tensor"));
        }
        let (out, inp) = (wq.shape[0], wq.shape[1]);
        let scales = ws.f32s();
        if scales.len() != out || wq.bytes.len() != out * inp {
            return Err(format!("{prefix}: mismatched weight/scale shapes"));
        }
        let tiles = out.div_ceil(16);
        let out_pad = tiles * 16;
        #[cfg(target_arch = "x86_64")]
        let use_vnni = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avxvnni");
        #[cfg(not(target_arch = "x86_64"))]
        let use_vnni = false;

        let weights = if use_vnni {
            #[cfg(target_arch = "x86_64")]
            {
                let inp_pad4 = inp.div_ceil(4) * 4;
                let k_blocks = inp_pad4 / 4;
                let mut w_q = vec![0i8; out_pad * inp_pad4];
                let mut w_s = vec![0f32; out_pad];
                let mut w_zp = vec![0i32; out_pad];
                for (r, &scale) in scales.iter().enumerate() {
                    let row = &wq.bytes[r * inp..(r + 1) * inp];
                    let (tile, lane) = (r >> 4, r & 15);
                    let mut sum_q = 0i32;
                    for (k, &q) in row.iter().enumerate() {
                        let qi = q as i8;
                        let (kb, kl) = (k >> 2, k & 3);
                        w_q[(tile * k_blocks + kb) * 64 + lane * 4 + kl] = qi;
                        sum_q += i32::from(qi);
                    }
                    w_s[r] = scale;
                    w_zp[r] = 128 * sum_q;
                }
                LinearWeights::Vnni { inp_pad4, w_q, w_s, w_zp }
            }
            #[cfg(not(target_arch = "x86_64"))]
            unreachable!()
        } else {
            let mut w = vec![0f32; out_pad * inp];
            for (r, &scale) in scales.iter().enumerate() {
                let row = &wq.bytes[r * inp..(r + 1) * inp];
                let tile_base = (r >> 4) * inp * 16 + (r & 15);
                for (k, &q) in row.iter().enumerate() {
                    w[tile_base + k * 16] = f32::from(q as i8) * scale;
                }
            }
            LinearWeights::F32(w)
        };
        let mut b = vec![0f32; out_pad];
        if let Some(bias) = tensors.get(&format!("{prefix}.b")) {
            let vals = bias.f32s();
            if vals.len() != out {
                return Err(format!("{prefix}.b: expected {out} bias values, got {}", vals.len()));
            }
            b[..out].copy_from_slice(&vals);
        }
        Ok(Self {
            out,
            out_pad,
            inp,
            weights,
            b,
        })
    }

    fn forward(&self, x: &[f32], n: usize, threads: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * self.out];
        self.forward_into(x, n, &mut out, threads);
        out
    }

    fn forward_into(&self, x: &[f32], n: usize, dst: &mut [f32], threads: usize) {
        if n == 0 || self.out == 0 {
            return;
        }
        linear_into(x, n, self, dst, threads);
    }
}

impl LayerNorm {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let w = req(tensors, &format!("{prefix}.w"))?.f32s();
        let b = req(tensors, &format!("{prefix}.b"))?.f32s();
        if w.len() != b.len() || w.is_empty() {
            return Err(format!("{prefix}: mismatched LayerNorm shapes"));
        }
        Ok(Self { w, b })
    }

    fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        let dim = self.w.len();
        let inv_n = (dim as f32).recip();
        for (src, dst) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let mean = src.iter().copied().sum::<f32>() * inv_n;
            let var = src
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_n;
            let inv_std = (var + 1e-5f32).sqrt().recip();
            for j in 0..dim {
                dst[j] = (src[j] - mean) * inv_std * self.w[j] + self.b[j];
            }
        }
    }

    fn forward_inplace(&self, x: &mut [f32]) {
        let dim = self.w.len();
        let inv_n = (dim as f32).recip();
        for row in x.chunks_exact_mut(dim) {
            let mean = row.iter().copied().sum::<f32>() * inv_n;
            let var = row
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                * inv_n;
            let inv_std = (var + 1e-5f32).sqrt().recip();
            for j in 0..dim {
                row[j] = (row[j] - mean) * inv_std * self.w[j] + self.b[j];
            }
        }
    }
}

impl Embedding {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let t = req(tensors, &format!("{prefix}.w"))?;
        if t.shape.len() != 2 {
            return Err(format!("{prefix}.w: expected 2D tensor"));
        }
        Ok(Self {
            rows: t.shape[0],
            dim: t.shape[1],
            w: t.f32s(),
        })
    }

    fn row(&self, idx: i64) -> &[f32] {
        let clamped = idx.clamp(0, (self.rows.saturating_sub(1)) as i64) as usize;
        &self.w[clamped * self.dim..(clamped + 1) * self.dim]
    }
}

impl TransformerLayer {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        has_spatial_bias: bool,
    ) -> Result<Self, String> {
        let norm1 = LayerNorm::load(tensors, &format!("{prefix}.norm1"))?;
        let norm2 = LayerNorm::load(tensors, &format!("{prefix}.norm2"))?;
        let q_norm = LayerNorm::load(tensors, &format!("{prefix}.q_norm"))?;
        let k_norm = LayerNorm::load(tensors, &format!("{prefix}.k_norm"))?;
        let head_dim = q_norm.w.len();
        let d = norm1.w.len();
        if head_dim == 0 || d % head_dim != 0 {
            return Err(format!("{prefix}: invalid d={d} head_dim={head_dim}"));
        }
        let spatial_bias = has_spatial_bias
            .then(|| Linear::load(tensors, &format!("{prefix}.spatial_bias")))
            .transpose()?;
        Ok(Self {
            heads: d / head_dim,
            head_dim,
            norm1,
            norm2,
            qkv: Linear::load(tensors, &format!("{prefix}.qkv"))?,
            out: Linear::load(tensors, &format!("{prefix}.out"))?,
            q_norm,
            k_norm,
            feed0: Linear::load(tensors, &format!("{prefix}.feed.0"))?,
            feed2: Linear::load(tensors, &format!("{prefix}.feed.2"))?,
            spatial_bias,
        })
    }
}

impl PairHeadNet {
    fn load(
        tensors: &HashMap<String, Tensor>,
        prefix: &str,
        link_dim: usize,
        far: f32,
    ) -> Result<Self, String> {
        Ok(Self {
            q: Linear::load(tensors, &format!("{prefix}.q"))?,
            k: Linear::load(tensors, &format!("{prefix}.k"))?,
            r0: Linear::load(tensors, &format!("{prefix}.r.0"))?,
            r2: Linear::load(tensors, &format!("{prefix}.r.2"))?,
            link_dim,
            far,
        })
    }
}

impl ConstructNet {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str, tree_layers: usize) -> Result<Self, String> {
        let in_proj = tensors
            .contains_key(&format!("{prefix}.in_proj.w_q"))
            .then(|| Linear::load(tensors, &format!("{prefix}.in_proj")))
            .transpose()?;
        let layers = (0..tree_layers)
            .map(|i| TransformerLayer::load(tensors, &format!("{prefix}.layers.{i}"), false))
            .collect::<Result<Vec<_>, _>>()?;
        let attn_bias = tensors
            .contains_key(&format!("{prefix}.attn_bias.w"))
            .then(|| Embedding::load(tensors, &format!("{prefix}.attn_bias")))
            .transpose()?;
        Ok(Self {
            in_proj,
            node_role: Embedding::load(tensors, &format!("{prefix}.node_role"))?,
            node_fam: Embedding::load(tensors, &format!("{prefix}.node_fam"))?,
            node_geom: Linear::load(tensors, &format!("{prefix}.node_geom"))?,
            enclosing: Linear::load(tensors, &format!("{prefix}.enclosing"))?,
            opener_proj: Linear::load(tensors, &format!("{prefix}.opener_proj"))?,
            layers,
            attn_bias,
            parent_q: Linear::load(tensors, &format!("{prefix}.parent.q"))?,
            parent_k: Linear::load(tensors, &format!("{prefix}.parent.k"))?,
            sibling_q: Linear::load(tensors, &format!("{prefix}.sibling.q"))?,
            sibling_k: Linear::load(tensors, &format!("{prefix}.sibling.k"))?,
            gap: Linear::load(tensors, &format!("{prefix}.gap"))?,
        })
    }
}

impl TokenSeqNet {
    fn load(tensors: &HashMap<String, Tensor>, prefix: &str) -> Result<Self, String> {
        let proj = Linear::load(tensors, &format!("{prefix}.proj"))?;
        let hidden = proj.out;
        let conv3_w = req(tensors, &format!("{prefix}.conv3_w"))?.f32s();
        let conv3_b = req(tensors, &format!("{prefix}.conv3_b"))?.f32s();
        let conv5_w = req(tensors, &format!("{prefix}.conv5_w"))?.f32s();
        let conv5_b = req(tensors, &format!("{prefix}.conv5_b"))?.f32s();
        if conv3_w.len() != 3 * hidden
            || conv3_b.len() != hidden
            || conv5_w.len() != 5 * hidden
            || conv5_b.len() != hidden
        {
            return Err(format!("{prefix}: mismatched conv weight shapes"));
        }
        Ok(Self {
            hidden,
            heads: 4,
            proj,
            conv3_w,
            conv3_b,
            conv5_w,
            conv5_b,
            pw: Linear::load(tensors, &format!("{prefix}.pw"))?,
            attn: Linear::load(tensors, &format!("{prefix}.attn"))?,
            out_ln: LayerNorm::load(tensors, &format!("{prefix}.out.0"))?,
            out_lin: Linear::load(tensors, &format!("{prefix}.out.1"))?,
        })
    }

    fn forward(
        &self,
        tok_vecs: &[f32],
        tok_counts: &[usize],
        n: usize,
        d: usize,
        threads: usize,
    ) -> Vec<f32> {
        let t_len: usize = tok_counts.iter().take(n).sum();
        if t_len == 0 || n == 0 {
            return vec![0.0f32; n * d];
        }
        let h = self.hidden;
        let mut x0 = self.proj.forward(&tok_vecs[..t_len * self.proj.inp], t_len, threads);
        silu(&mut x0);

        let mut pw_in = vec![0.0f32; t_len * 2 * h];
        let mut at = 0usize;
        for &c in tok_counts.iter().take(n) {
            for p in 0..c {
                let row_base = (at + p) * 2 * h;
                pw_in[row_base..row_base + h].copy_from_slice(&self.conv3_b);
                for k_idx in 0..3 {
                    let q = p as isize + (k_idx as isize - 1);
                    if q >= 0 && (q as usize) < c {
                        let src = &x0[(at + q as usize) * h..(at + q as usize + 1) * h];
                        let w = &self.conv3_w[k_idx * h..(k_idx + 1) * h];
                        let dst = &mut pw_in[row_base..row_base + h];
                        for j in 0..h {
                            dst[j] += src[j] * w[j];
                        }
                    }
                }
                pw_in[row_base + h..row_base + 2 * h].copy_from_slice(&self.conv5_b);
                for k_idx in 0..5 {
                    let q = p as isize + (k_idx as isize - 2);
                    if q >= 0 && (q as usize) < c {
                        let src = &x0[(at + q as usize) * h..(at + q as usize + 1) * h];
                        let w = &self.conv5_w[k_idx * h..(k_idx + 1) * h];
                        let dst = &mut pw_in[row_base + h..row_base + 2 * h];
                        for j in 0..h {
                            dst[j] += src[j] * w[j];
                        }
                    }
                }
            }
            at += c;
        }

        let mut pw_out = self.pw.forward(&pw_in, t_len, threads);
        silu(&mut pw_out);
        for (dst, &src) in x0.iter_mut().zip(&pw_out) {
            *dst += src;
        }
        drop(pw_in);
        drop(pw_out);

        let logits = self.attn.forward(&x0, t_len, threads);
        let heads = self.heads;
        let head_dim = h / heads;
        let mut feat = vec![0.0f32; n * 3 * h];
        let mut at = 0usize;
        for (i, &c) in tok_counts.iter().take(n).enumerate() {
            if c == 0 {
                continue;
            }
            let row = &mut feat[i * 3 * h..(i + 1) * 3 * h];
            for head in 0..heads {
                let mut top = f32::NEG_INFINITY;
                for p in 0..c {
                    let l = logits[(at + p) * heads + head];
                    if l > top {
                        top = l;
                    }
                }
                let mut sum_w = 0.0f32;
                for p in 0..c {
                    sum_w += (logits[(at + p) * heads + head] - top).exp();
                }
                let inv = sum_w.max(1e-9).recip();
                let dst = &mut row[head * head_dim..(head + 1) * head_dim];
                for p in 0..c {
                    let w = (logits[(at + p) * heads + head] - top).exp() * inv;
                    let src = &x0[(at + p) * h + head * head_dim..(at + p) * h + (head + 1) * head_dim];
                    for j in 0..head_dim {
                        dst[j] += w * src[j];
                    }
                }
            }
            let p_end = c.min(3);
            let p_inv = (p_end as f32).recip();
            for p in 0..p_end {
                let src = &x0[(at + p) * h..(at + p + 1) * h];
                let dst = &mut row[h..2 * h];
                for j in 0..h {
                    dst[j] += src[j] * p_inv;
                }
            }
            let s_start = c.saturating_sub(2);
            let s_inv = ((c - s_start) as f32).recip();
            for p in s_start..c {
                let src = &x0[(at + p) * h..(at + p + 1) * h];
                let dst = &mut row[2 * h..3 * h];
                for j in 0..h {
                    dst[j] += src[j] * s_inv;
                }
            }
            at += c;
        }
        self.out_ln.forward_inplace(&mut feat);
        let mut res = self.out_lin.forward(&feat, n, threads);
        for (i, &c) in tok_counts.iter().take(n).enumerate() {
            if c == 0 {
                res[i * d..(i + 1) * d].fill(0.0);
            }
        }
        res
    }
}

impl PagesNet {
    fn load(tensors: &HashMap<String, Tensor>, layers: usize) -> Result<Self, String> {
        Ok(Self {
            in_proj0: Linear::load(tensors, "pages.in_proj.0")?,
            in_proj2: LayerNorm::load(tensors, "pages.in_proj.2")?,
            encoder: (0..layers)
                .map(|i| TransformerLayer::load(tensors, &format!("pages.encoder.{i}"), false))
                .collect::<Result<Vec<_>, _>>()?,
            back0: LayerNorm::load(tensors, "pages.back.0")?,
            back1: Linear::load(tensors, "pages.back.1")?,
        })
    }
}

impl DocCtxNet {
    fn load(tensors: &HashMap<String, Tensor>) -> Result<Self, String> {
        Ok(Self {
            ln0: LayerNorm::load(tensors, "order.doc_ctx.0")?,
            lin1: Linear::load(tensors, "order.doc_ctx.1")?,
            lin3: Linear::load(tensors, "order.doc_ctx.3")?,
        })
    }
}

impl GlobalBlocksNet {
    fn load(tensors: &HashMap<String, Tensor>, layers: usize) -> Result<Self, String> {
        Ok(Self {
            in_ln0: LayerNorm::load(tensors, "order.global_blocks.in_proj.0")?,
            in_lin1: Linear::load(tensors, "order.global_blocks.in_proj.1")?,
            in_lin3: Linear::load(tensors, "order.global_blocks.in_proj.3")?,
            encoder: (0..layers)
                .map(|i| {
                    TransformerLayer::load(
                        tensors,
                        &format!("order.global_blocks.encoder.{i}"),
                        false,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?,
            back_ln0: LayerNorm::load(tensors, "order.global_blocks.back.0")?,
            back_lin1: Linear::load(tensors, "order.global_blocks.back.1")?,
        })
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn dot4_scalar(x: &[f32], w: &[f32]) -> f32 {
    let inp = x.len();
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut k = 0usize;
    while k + 4 <= inp {
        a0 += x[k] * w[k];
        a1 += x[k + 1] * w[k + 1];
        a2 += x[k + 2] * w[k + 2];
        a3 += x[k + 3] * w[k + 3];
        k += 4;
    }
    let mut s = (a0 + a1) + (a2 + a3);
    while k < inp {
        s += x[k] * w[k];
        k += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let hi64 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, hi64))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_avx2(x: &[f32], w: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let inp = x.len().min(w.len());
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut k = 0usize;
    while k + 8 <= inp {
        let xv = _mm256_loadu_ps(xp.add(k));
        let wv = _mm256_loadu_ps(wp.add(k));
        acc = _mm256_fmadd_ps(xv, wv, acc);
        k += 8;
    }
    let mut s = hsum256_ps(acc);
    while k < inp {
        s += *xp.add(k) * *wp.add(k);
        k += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fmadd_scaled_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let len = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let pv = _mm256_set1_ps(scale);
    let mut k = 0usize;
    while k + 8 <= len {
        let dv = _mm256_loadu_ps(dp.add(k));
        let sv = _mm256_loadu_ps(sp.add(k));
        _mm256_storeu_ps(dp.add(k), _mm256_fmadd_ps(sv, pv, dv));
        k += 8;
    }
    while k < len {
        *dp.add(k) += scale * *sp.add(k);
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_chunk_avx2(x: &[f32], rows: usize, lin: &Linear, w: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    if rows == 0 || lin.out == 0 {
        return;
    }
    let inp = lin.inp;
    let out_dim = lin.out;
    let tiles = lin.out_pad / 16;
    assert!(
        x.len() >= rows * inp
            && w.len() >= lin.out_pad * inp
            && lin.b.len() >= lin.out_pad
            && dst.len() >= rows * out_dim
    );
    let x_base = x.as_ptr();
    let w_base = w.as_ptr();
    let b_base = lin.b.as_ptr();
    let dst_base = dst.as_mut_ptr();
    let tile_stride = inp * 16;

    let mut r_block = 0usize;
    while r_block < rows {
        let r_end = (r_block + 96).min(rows);
        for tile in 0..tiles {
            let c = tile * 16;
            let rem = out_dim - c;
            let full_tile = rem >= 16;
            let b_lo = _mm256_loadu_ps(b_base.add(c));
            let b_hi = _mm256_loadu_ps(b_base.add(c + 8));
            let w_tile = w_base.add(tile * tile_stride);

            let mut r = r_block;
            while r + 6 <= r_end {
                let xp0 = x_base.add(r * inp);
                let xp1 = x_base.add((r + 1) * inp);
                let xp2 = x_base.add((r + 2) * inp);
                let xp3 = x_base.add((r + 3) * inp);
                let xp4 = x_base.add((r + 4) * inp);
                let xp5 = x_base.add((r + 5) * inp);

                let (mut a0, mut b0) = (b_lo, b_hi);
                let (mut a1, mut b1) = (b_lo, b_hi);
                let (mut a2, mut b2) = (b_lo, b_hi);
                let (mut a3, mut b3) = (b_lo, b_hi);
                let (mut a4, mut b4) = (b_lo, b_hi);
                let (mut a5, mut b5) = (b_lo, b_hi);

                for k in 0..inp {
                    let wp = w_tile.add(k * 16);
                    let w0 = _mm256_loadu_ps(wp);
                    let w1 = _mm256_loadu_ps(wp.add(8));

                    let x0 = _mm256_set1_ps(*xp0.add(k));
                    a0 = _mm256_fmadd_ps(x0, w0, a0);
                    b0 = _mm256_fmadd_ps(x0, w1, b0);

                    let x1 = _mm256_set1_ps(*xp1.add(k));
                    a1 = _mm256_fmadd_ps(x1, w0, a1);
                    b1 = _mm256_fmadd_ps(x1, w1, b1);

                    let x2 = _mm256_set1_ps(*xp2.add(k));
                    a2 = _mm256_fmadd_ps(x2, w0, a2);
                    b2 = _mm256_fmadd_ps(x2, w1, b2);

                    let x3 = _mm256_set1_ps(*xp3.add(k));
                    a3 = _mm256_fmadd_ps(x3, w0, a3);
                    b3 = _mm256_fmadd_ps(x3, w1, b3);

                    let x4 = _mm256_set1_ps(*xp4.add(k));
                    a4 = _mm256_fmadd_ps(x4, w0, a4);
                    b4 = _mm256_fmadd_ps(x4, w1, b4);

                    let x5 = _mm256_set1_ps(*xp5.add(k));
                    a5 = _mm256_fmadd_ps(x5, w0, a5);
                    b5 = _mm256_fmadd_ps(x5, w1, b5);
                }

                let accs = [(a0, b0), (a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5)];
                if full_tile {
                    for (ri, (alo, ahi)) in accs.into_iter().enumerate() {
                        let dp = dst_base.add((r + ri) * out_dim + c);
                        _mm256_storeu_ps(dp, alo);
                        _mm256_storeu_ps(dp.add(8), ahi);
                    }
                } else {
                    let mut tmp = [0.0f32; 16];
                    for (ri, (alo, ahi)) in accs.into_iter().enumerate() {
                        _mm256_storeu_ps(tmp.as_mut_ptr(), alo);
                        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), ahi);
                        std::ptr::copy_nonoverlapping(
                            tmp.as_ptr(),
                            dst_base.add((r + ri) * out_dim + c),
                            rem,
                        );
                    }
                }
                r += 6;
            }
            while r < r_end {
                let xp0 = x_base.add(r * inp);
                let mut a0 = b_lo;
                let mut b0 = b_hi;
                for k in 0..inp {
                    let wp = w_tile.add(k * 16);
                    let w0 = _mm256_loadu_ps(wp);
                    let w1 = _mm256_loadu_ps(wp.add(8));
                    let x0 = _mm256_set1_ps(*xp0.add(k));
                    a0 = _mm256_fmadd_ps(x0, w0, a0);
                    b0 = _mm256_fmadd_ps(x0, w1, b0);
                }
                let dp = dst_base.add(r * out_dim + c);
                if full_tile {
                    _mm256_storeu_ps(dp, a0);
                    _mm256_storeu_ps(dp.add(8), b0);
                } else {
                    let mut tmp = [0.0f32; 16];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), a0);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), b0);
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), dp, rem);
                }
                r += 1;
            }
        }
        r_block = r_end;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn hsum128_ps(v: core::arch::wasm32::v128) -> f32 {
    use core::arch::wasm32::*;
    (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
        + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn dot4_wasm(x: &[f32], w: &[f32]) -> f32 {
    use core::arch::wasm32::*;
    let inp = x.len().min(w.len());
    let xp = x.as_ptr();
    let wp = w.as_ptr();
    let mut acc = f32x4_splat(0.0);
    let mut k = 0usize;
    while k + 4 <= inp {
        // SAFETY: k + 4 <= inp <= min(x.len(), w.len()).
        let (xv, wv) = unsafe { (v128_load(xp.add(k) as *const v128), v128_load(wp.add(k) as *const v128)) };
        acc = f32x4_add(acc, f32x4_mul(xv, wv));
        k += 4;
    }
    let mut s = hsum128_ps(acc);
    while k < inp {
        s += x[k] * w[k];
        k += 1;
    }
    s
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn fmadd_scaled_wasm(dst: &mut [f32], src: &[f32], scale: f32) {
    use core::arch::wasm32::*;
    let len = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let pv = f32x4_splat(scale);
    let mut k = 0usize;
    while k + 4 <= len {
        // SAFETY: k + 4 <= len <= min(dst.len(), src.len()).
        unsafe {
            let dv = v128_load(dp.add(k) as *const v128);
            let sv = v128_load(sp.add(k) as *const v128);
            v128_store(dp.add(k) as *mut v128, f32x4_add(dv, f32x4_mul(sv, pv)));
        }
        k += 4;
    }
    while k < len {
        dst[k] += scale * src[k];
        k += 1;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn linear_chunk_wasm(x: &[f32], rows: usize, lin: &Linear, w: &[f32], dst: &mut [f32]) {
    use core::arch::wasm32::*;
    if rows == 0 || lin.out == 0 {
        return;
    }
    let inp = lin.inp;
    let out_dim = lin.out;
    let tiles = lin.out_pad / 16;
    assert!(
        x.len() >= rows * inp
            && w.len() >= lin.out_pad * inp
            && lin.b.len() >= lin.out_pad
            && dst.len() >= rows * out_dim
    );
    let x_base = x.as_ptr();
    let w_base = w.as_ptr();
    let b_base = lin.b.as_ptr();
    let dst_base = dst.as_mut_ptr();
    let tile_stride = inp * 16;

    let mut r_block = 0usize;
    while r_block < rows {
        let r_end = (r_block + 96).min(rows);
        for tile in 0..tiles {
            let w_tile = unsafe { w_base.add(tile * tile_stride) };
            for half in 0..2 {
                let c = tile * 16 + half * 8;
                if c >= out_dim {
                    break;
                }
                let rem = out_dim - c;
                let full_half = rem >= 8;
                let w_off = half * 8;
                // SAFETY: c + 8 <= out_pad == lin.b.len().
                let (b_lo, b_hi) = unsafe {
                    (
                        v128_load(b_base.add(c) as *const v128),
                        v128_load(b_base.add(c + 4) as *const v128),
                    )
                };
                let mut r = r_block;
                while r + 4 <= r_end {
                    let (xp0, xp1, xp2, xp3) = unsafe {
                        (
                            x_base.add(r * inp),
                            x_base.add((r + 1) * inp),
                            x_base.add((r + 2) * inp),
                            x_base.add((r + 3) * inp),
                        )
                    };
                    let (mut a0, mut b0) = (b_lo, b_hi);
                    let (mut a1, mut b1) = (b_lo, b_hi);
                    let (mut a2, mut b2) = (b_lo, b_hi);
                    let (mut a3, mut b3) = (b_lo, b_hi);
                    for k in 0..inp {
                        // SAFETY: (tile * tile_stride) + k * 16 + w_off + 8 <= out_pad * inp.
                        unsafe {
                            let wp = w_tile.add(k * 16 + w_off);
                            let w0 = v128_load(wp as *const v128);
                            let w1 = v128_load(wp.add(4) as *const v128);

                            let x0 = f32x4_splat(*xp0.add(k));
                            a0 = f32x4_add(a0, f32x4_mul(x0, w0));
                            b0 = f32x4_add(b0, f32x4_mul(x0, w1));

                            let x1 = f32x4_splat(*xp1.add(k));
                            a1 = f32x4_add(a1, f32x4_mul(x1, w0));
                            b1 = f32x4_add(b1, f32x4_mul(x1, w1));

                            let x2 = f32x4_splat(*xp2.add(k));
                            a2 = f32x4_add(a2, f32x4_mul(x2, w0));
                            b2 = f32x4_add(b2, f32x4_mul(x2, w1));

                            let x3 = f32x4_splat(*xp3.add(k));
                            a3 = f32x4_add(a3, f32x4_mul(x3, w0));
                            b3 = f32x4_add(b3, f32x4_mul(x3, w1));
                        }
                    }
                    let accs = [(a0, b0), (a1, b1), (a2, b2), (a3, b3)];
                    if full_half {
                        for (ri, (alo, ahi)) in accs.into_iter().enumerate() {
                            unsafe {
                                let dp = dst_base.add((r + ri) * out_dim + c);
                                v128_store(dp as *mut v128, alo);
                                v128_store(dp.add(4) as *mut v128, ahi);
                            }
                        }
                    } else {
                        let mut tmp = [0.0f32; 8];
                        for (ri, (alo, ahi)) in accs.into_iter().enumerate() {
                            unsafe {
                                v128_store(tmp.as_mut_ptr() as *mut v128, alo);
                                v128_store(tmp.as_mut_ptr().add(4) as *mut v128, ahi);
                                core::ptr::copy_nonoverlapping(
                                    tmp.as_ptr(),
                                    dst_base.add((r + ri) * out_dim + c),
                                    rem,
                                );
                            }
                        }
                    }
                    r += 4;
                }
                while r < r_end {
                    let xp0 = unsafe { x_base.add(r * inp) };
                    let mut a0 = b_lo;
                    let mut b0 = b_hi;
                    for k in 0..inp {
                        unsafe {
                            let wp = w_tile.add(k * 16 + w_off);
                            let w0 = v128_load(wp as *const v128);
                            let w1 = v128_load(wp.add(4) as *const v128);
                            let x0 = f32x4_splat(*xp0.add(k));
                            a0 = f32x4_add(a0, f32x4_mul(x0, w0));
                            b0 = f32x4_add(b0, f32x4_mul(x0, w1));
                        }
                    }
                    unsafe {
                        let dp = dst_base.add(r * out_dim + c);
                        if full_half {
                            v128_store(dp as *mut v128, a0);
                            v128_store(dp.add(4) as *mut v128, b0);
                        } else {
                            let mut tmp = [0.0f32; 8];
                            v128_store(tmp.as_mut_ptr() as *mut v128, a0);
                            v128_store(tmp.as_mut_ptr().add(4) as *mut v128, b0);
                            core::ptr::copy_nonoverlapping(tmp.as_ptr(), dp, rem);
                        }
                    }
                    r += 1;
                }
            }
        }
        r_block = r_end;
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn fmadd_scaled_scalar(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += scale * s;
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn linear_chunk_scalar(x: &[f32], rows: usize, lin: &Linear, w: &[f32], dst: &mut [f32]) {
    if rows == 0 || lin.out == 0 {
        return;
    }
    let inp = lin.inp;
    let out_dim = lin.out;
    let tiles = lin.out_pad / 16;
    assert!(
        x.len() >= rows * inp
            && w.len() >= lin.out_pad * inp
            && lin.b.len() >= lin.out_pad
            && dst.len() >= rows * out_dim
    );
    let tile_stride = inp * 16;
    let mut r_block = 0usize;
    while r_block < rows {
        let r_end = (r_block + 96).min(rows);
        for tile in 0..tiles {
            let c = tile * 16;
            let rem = (out_dim - c).min(16);
            let mut b_init = [0.0f32; 16];
            b_init.copy_from_slice(&lin.b[c..c + 16]);
            let w_tile = &w[tile * tile_stride..(tile + 1) * tile_stride];
            let mut r = r_block;
            while r + 4 <= r_end {
                let x0 = &x[r * inp..(r + 1) * inp];
                let x1 = &x[(r + 1) * inp..(r + 2) * inp];
                let x2 = &x[(r + 2) * inp..(r + 3) * inp];
                let x3 = &x[(r + 3) * inp..(r + 4) * inp];
                let mut a0 = b_init;
                let mut a1 = b_init;
                let mut a2 = b_init;
                let mut a3 = b_init;
                for k in 0..inp {
                    let w = &w_tile[k * 16..k * 16 + 16];
                    let (s0, s1, s2, s3) = (x0[k], x1[k], x2[k], x3[k]);
                    for m in 0..16 {
                        let wm = w[m];
                        a0[m] += s0 * wm;
                        a1[m] += s1 * wm;
                        a2[m] += s2 * wm;
                        a3[m] += s3 * wm;
                    }
                }
                for (ri, acc) in [a0, a1, a2, a3].iter().enumerate() {
                    let d = (r + ri) * out_dim + c;
                    dst[d..d + rem].copy_from_slice(&acc[..rem]);
                }
                r += 4;
            }
            while r < r_end {
                let x0 = &x[r * inp..(r + 1) * inp];
                let mut a0 = b_init;
                for k in 0..inp {
                    let w = &w_tile[k * 16..k * 16 + 16];
                    let s0 = x0[k];
                    for m in 0..16 {
                        a0[m] += s0 * w[m];
                    }
                }
                let d = r * out_dim + c;
                dst[d..d + rem].copy_from_slice(&a0[..rem]);
                r += 1;
            }
        }
        r_block = r_end;
    }
}


#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn linear_chunk_avxvnni(
    x: &[f32],
    rows: usize,
    lin: &Linear,
    inp_pad4: usize,
    w_q: &[i8],
    w_s: &[f32],
    w_zp: &[i32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    if rows == 0 || lin.out == 0 {
        return;
    }
    let inp = lin.inp;
    let out_dim = lin.out;
    let tiles = lin.out_pad / 16;
    let k_blocks = inp_pad4 / 4;
    assert!(
        x.len() >= rows * inp
            && w_q.len() >= lin.out_pad * inp_pad4
            && w_s.len() >= lin.out_pad
            && w_zp.len() >= lin.out_pad
            && lin.b.len() >= lin.out_pad
            && dst.len() >= rows * out_dim
    );

    let mut x_q = vec![128u8; rows * inp_pad4];
    let mut x_s = vec![0f32; rows];
    for r in 0..rows {
        let xr = &x[r * inp..(r + 1) * inp];
        let mut max_abs = 0f32;
        for &v in xr {
            max_abs = max_abs.max(v.abs());
        }
        if max_abs > 0.0 {
            let inv = 127.0 / max_abs;
            x_s[r] = max_abs / 127.0;
            let dst_r = &mut x_q[r * inp_pad4..r * inp_pad4 + inp];
            for k in 0..inp {
                dst_r[k] = ((xr[k] * inv).round().clamp(-127.0, 127.0) as i32 + 128) as u8;
            }
        }
    }

    let xq_base = x_q.as_ptr();
    let wq_base = w_q.as_ptr();
    let ws_base = w_s.as_ptr();
    let zp_base = w_zp.as_ptr();
    let b_base = lin.b.as_ptr();
    let dst_base = dst.as_mut_ptr();
    let tile_stride = k_blocks * 64;

    let mut r_block = 0usize;
    while r_block < rows {
        let r_end = (r_block + 96).min(rows);
        for tile in 0..tiles {
            let c = tile * 16;
            let rem = out_dim - c;
            let full_tile = rem >= 16;
            let w_tile = wq_base.add(tile * tile_stride);
            let ws0 = _mm256_loadu_ps(ws_base.add(c));
            let ws1 = _mm256_loadu_ps(ws_base.add(c + 8));
            let zp0 = _mm256_loadu_si256(zp_base.add(c) as *const __m256i);
            let zp1 = _mm256_loadu_si256(zp_base.add(c + 8) as *const __m256i);
            let b0 = _mm256_loadu_ps(b_base.add(c));
            let b1 = _mm256_loadu_ps(b_base.add(c + 8));

            let mut r = r_block;
            while r + 4 <= r_end {
                let (mut a0, mut c0) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let (mut a1, mut c1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let (mut a2, mut c2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let (mut a3, mut c3) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let xp0 = xq_base.add(r * inp_pad4);
                let xp1 = xq_base.add((r + 1) * inp_pad4);
                let xp2 = xq_base.add((r + 2) * inp_pad4);
                let xp3 = xq_base.add((r + 3) * inp_pad4);
                for kb in 0..k_blocks {
                    let wp = w_tile.add(kb * 64);
                    let w0 = _mm256_loadu_si256(wp as *const __m256i);
                    let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                    let x0 = _mm256_set1_epi32(*(xp0.add(kb * 4) as *const i32));
                    a0 = _mm256_dpbusd_avx_epi32(a0, x0, w0);
                    c0 = _mm256_dpbusd_avx_epi32(c0, x0, w1);
                    let x1 = _mm256_set1_epi32(*(xp1.add(kb * 4) as *const i32));
                    a1 = _mm256_dpbusd_avx_epi32(a1, x1, w0);
                    c1 = _mm256_dpbusd_avx_epi32(c1, x1, w1);
                    let x2 = _mm256_set1_epi32(*(xp2.add(kb * 4) as *const i32));
                    a2 = _mm256_dpbusd_avx_epi32(a2, x2, w0);
                    c2 = _mm256_dpbusd_avx_epi32(c2, x2, w1);
                    let x3 = _mm256_set1_epi32(*(xp3.add(kb * 4) as *const i32));
                    a3 = _mm256_dpbusd_avx_epi32(a3, x3, w0);
                    c3 = _mm256_dpbusd_avx_epi32(c3, x3, w1);
                }
                for (i, (lo, hi)) in [(a0, c0), (a1, c1), (a2, c2), (a3, c3)].into_iter().enumerate() {
                    let xs = _mm256_set1_ps(x_s[r + i]);
                    let o0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(lo, zp0)), _mm256_mul_ps(xs, ws0), b0);
                    let o1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi, zp1)), _mm256_mul_ps(xs, ws1), b1);
                    let dp = dst_base.add((r + i) * out_dim + c);
                    if full_tile {
                        _mm256_storeu_ps(dp, o0);
                        _mm256_storeu_ps(dp.add(8), o1);
                    } else {
                        let mut tmp = [0f32; 16];
                        _mm256_storeu_ps(tmp.as_mut_ptr(), o0);
                        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), o1);
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), dp, rem);
                    }
                }
                r += 4;
            }
            while r < r_end {
                let (mut a0, mut c0) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let xp0 = xq_base.add(r * inp_pad4);
                for kb in 0..k_blocks {
                    let wp = w_tile.add(kb * 64);
                    let w0 = _mm256_loadu_si256(wp as *const __m256i);
                    let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                    let x0 = _mm256_set1_epi32(*(xp0.add(kb * 4) as *const i32));
                    a0 = _mm256_dpbusd_avx_epi32(a0, x0, w0);
                    c0 = _mm256_dpbusd_avx_epi32(c0, x0, w1);
                }
                let xs = _mm256_set1_ps(x_s[r]);
                let o0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a0, zp0)), _mm256_mul_ps(xs, ws0), b0);
                let o1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(c0, zp1)), _mm256_mul_ps(xs, ws1), b1);
                let dp = dst_base.add(r * out_dim + c);
                if full_tile {
                    _mm256_storeu_ps(dp, o0);
                    _mm256_storeu_ps(dp.add(8), o1);
                } else {
                    let mut tmp = [0f32; 16];
                    _mm256_storeu_ps(tmp.as_mut_ptr(), o0);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), o1);
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), dp, rem);
                }
                r += 1;
            }
        }
        r_block = r_end;
    }
}

#[inline(always)]
fn linear_chunk(x: &[f32], rows: usize, lin: &Linear, dst: &mut [f32]) {
    match &lin.weights {
        #[cfg(target_arch = "x86_64")]
        LinearWeights::Vnni { inp_pad4, w_q, w_s, w_zp } => {
            // SAFETY: LinearWeights::Vnni is only constructed when AVX2+FMA+AVX-VNNI are detected.
            unsafe { linear_chunk_avxvnni(x, rows, lin, *inp_pad4, w_q, w_s, w_zp, dst) };
        }
        LinearWeights::F32(w) => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2+FMA availability checked above; linear_chunk_avx2 asserts all slice bounds up front.
                unsafe { linear_chunk_avx2(x, rows, lin, w, dst) };
                return;
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                linear_chunk_wasm(x, rows, lin, w, dst);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                linear_chunk_scalar(x, rows, lin, w, dst);
            }
        }
    }
}

fn linear_into(x: &[f32], n: usize, lin: &Linear, dst: &mut [f32], threads: usize) {
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 && n >= 256 && lin.out * lin.inp >= 16_384 {
        let workers = threads.min(n / 128).max(1);
        if workers > 1 {
            let chunk_rows = n.div_ceil(workers);
            std::thread::scope(|scope| {
                for (t, out_chunk) in dst.chunks_mut(chunk_rows * lin.out).enumerate() {
                    let row_start = t * chunk_rows;
                    let rows = out_chunk.len() / lin.out;
                    let x_chunk = &x[row_start * lin.inp..(row_start + rows) * lin.inp];
                    scope.spawn(move || linear_chunk(x_chunk, rows, lin, out_chunk));
                }
            });
            return;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = threads;
    linear_chunk(x, n, lin, dst);
}

fn rotary(n: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|k| 10_000.0f32.powf(-(2.0 * k as f32) / head_dim as f32))
        .collect();
    let mut cos = Vec::with_capacity(n * half);
    let mut sin = Vec::with_capacity(n * half);
    for pos in 0..n {
        let p = pos as f32;
        for &f in &freqs {
            let a = p * f;
            cos.push(a.cos());
            sin.push(a.sin());
        }
    }
    (cos, sin)
}

#[inline(always)]
fn apply_rope(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    for (k, (&c, &s)) in cos.iter().zip(sin).enumerate() {
        let even = v[2 * k];
        let odd = v[2 * k + 1];
        v[2 * k] = even * c - odd * s;
        v[2 * k + 1] = even * s + odd * c;
    }
}

#[derive(Default)]
struct LayerScratch {
    normed: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    projected: Vec<f32>,
    hidden: Vec<f32>,
}

fn ensure_len(buf: &mut Vec<f32>, len: usize) {
    if buf.len() != len {
        buf.resize(len, 0.0);
    }
}

fn feed_residual(
    layer: &TransformerLayer,
    x: &mut [f32],
    n: usize,
    threads: usize,
    scratch: &mut LayerScratch,
) {
    let d = layer.norm2.w.len();
    ensure_len(&mut scratch.normed, n * d);
    layer.norm2.forward_into(x, &mut scratch.normed);
    ensure_len(&mut scratch.hidden, n * layer.feed0.out);
    layer.feed0.forward_into(&scratch.normed, n, &mut scratch.hidden, threads);
    for v in &mut scratch.hidden {
        let r = v.max(0.0);
        *v = r * r;
    }
    ensure_len(&mut scratch.projected, n * d);
    layer.feed2.forward_into(&scratch.hidden, n, &mut scratch.projected, threads);
    for (dst, &src) in x.iter_mut().zip(&scratch.projected) {
        *dst += src;
    }
}

/// Split `qkv` `[n, 3*d]` into head-major `[heads, n, head_dim]` `(q, k, v)`, apply `q_norm`/`k_norm`, and optional RoPE.
fn prepare_qkv(
    layer: &TransformerLayer,
    x: &[f32],
    n: usize,
    rope: Option<(&[f32], &[f32])>,
    threads: usize,
    scratch: &mut LayerScratch,
) {
    let d = layer.norm1.w.len();
    let h = layer.heads;
    let s = layer.head_dim;
    let half = s / 2;
    ensure_len(&mut scratch.normed, n * d);
    layer.norm1.forward_into(x, &mut scratch.normed);
    ensure_len(&mut scratch.qkv, n * 3 * d);
    layer.qkv.forward_into(&scratch.normed, n, &mut scratch.qkv, threads);
    ensure_len(&mut scratch.q, h * n * s);
    ensure_len(&mut scratch.k, h * n * s);
    ensure_len(&mut scratch.v, h * n * s);
    let qkv = &scratch.qkv;
    let q = &mut scratch.q;
    let k = &mut scratch.k;
    let v = &mut scratch.v;
    let run_head = |head: usize, q_head: &mut [f32], k_head: &mut [f32], v_head: &mut [f32]| {
        let h_off = head * s;
        for pos in 0..n {
            let base = pos * 3 * d;
            let off = pos * s;
            let q_dst = &mut q_head[off..off + s];
            let k_dst = &mut k_head[off..off + s];
            let v_dst = &mut v_head[off..off + s];
            layer
                .q_norm
                .forward_into(&qkv[base + h_off..base + h_off + s], q_dst);
            layer
                .k_norm
                .forward_into(&qkv[base + d + h_off..base + d + h_off + s], k_dst);
            v_dst.copy_from_slice(&qkv[base + 2 * d + h_off..base + 2 * d + h_off + s]);
            if let Some((cos, sin)) = rope {
                let r_off = pos * half;
                apply_rope(q_dst, &cos[r_off..r_off + half], &sin[r_off..r_off + half]);
                apply_rope(k_dst, &cos[r_off..r_off + half], &sin[r_off..r_off + half]);
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if threads > 1 && n >= 256 && h > 1 {
        let stride = n * s;
        std::thread::scope(|scope| {
            for (head, ((qh, kh), vh)) in q
                .chunks_mut(stride)
                .zip(k.chunks_mut(stride))
                .zip(v.chunks_mut(stride))
                .enumerate()
            {
                scope.spawn(move || run_head(head, qh, kh, vh));
            }
        });
    } else {
        let stride = n * s;
        for (head, ((qh, kh), vh)) in q
            .chunks_mut(stride)
            .zip(k.chunks_mut(stride))
            .zip(v.chunks_mut(stride))
            .enumerate()
        {
            run_head(head, qh, kh, vh);
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let stride = n * s;
        for (head, ((qh, kh), vh)) in q
            .chunks_mut(stride)
            .zip(k.chunks_mut(stride))
            .zip(v.chunks_mut(stride))
            .enumerate()
        {
            run_head(head, qh, kh, vh);
        }
    }
}

/// Half-window for Construct self-attention (`2 * 256 + 1 = 513` neighbor nodes), bounding long statutes to O(h * W).
const CONSTRUCT_WINDOW: usize = 256;

struct TreeAttnBias<'a> {
    nodes: &'a super::trees::Nodes<'a>,
    latest: &'a [Option<usize>],
    emb: &'a Embedding,
}

#[inline(always)]
fn exp_sum_scalar(scores: &mut [f32], top: f32) -> f32 {
    let mut total = 0.0f32;
    for sc in scores {
        let e = (*sc - top).exp();
        *sc = e;
        total += e;
    }
    total
}

/// 8-wide AVX2 `exp(x - top)` + sum for softmax (`x - top <= 0`).
/// Uses range reduction `z = k * ln(2) + r` with degree-5 minimax polynomial (< 1e-6 rel err).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_avx2(scores: &mut [f32], top: f32) -> f32 {
    use std::arch::x86_64::*;
    let len = scores.len();
    let ptr = scores.as_mut_ptr();
    let v_top = _mm256_set1_ps(top);
    let v_min = _mm256_set1_ps(-87.336544f32);
    let v_log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let v_ln2_hi = _mm256_set1_ps(0.693359375f32);
    let v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f32);
    let c5 = _mm256_set1_ps(1.9875691500e-4f32);
    let c4 = _mm256_set1_ps(1.3981999507e-3f32);
    let c3 = _mm256_set1_ps(8.3334519073e-3f32);
    let c2 = _mm256_set1_ps(4.1665795894e-2f32);
    let c1 = _mm256_set1_ps(1.6666665459e-1f32);
    let c0 = _mm256_set1_ps(5.0000001201e-1f32);
    let v_one = _mm256_set1_ps(1.0f32);
    let v_bias = _mm256_set1_epi32(127);

    let mut v_sum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        let x_raw = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), v_top);
        let in_range = _mm256_cmp_ps(x_raw, v_min, _CMP_GT_OQ);
        let x = _mm256_max_ps(x_raw, v_min);
        let kf = _mm256_round_ps(_mm256_mul_ps(x, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_fnmadd_ps(kf, v_ln2_lo, _mm256_fnmadd_ps(kf, v_ln2_hi, x));
        let mut p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c1);
        p = _mm256_fmadd_ps(p, r, c0);
        p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, v_one));
        let ki = _mm256_cvtps_epi32(kf);
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, v_bias), 23));
        let e = _mm256_and_ps(_mm256_mul_ps(p, pow2), in_range);
        _mm256_storeu_ps(ptr.add(i), e);
        v_sum = _mm256_add_ps(v_sum, e);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(v_sum, 1);
    let lo = _mm256_castps256_ps128(v_sum);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut total = _mm_cvtss_f32(s1);
    while i < len {
        let e = (*ptr.add(i) - top).exp();
        *ptr.add(i) = e;
        total += e;
        i += 1;
    }
    total
}

macro_rules! full_attn_body {
    (
        $row_start:expr, $rows:expr, $n:expr, $h:expr, $s:expr, $d:expr, $scale:expr,
        $q:expr, $k:expr, $v:expr, $window:expr, $tree_bias:expr, $dst_chunk:expr, $dot:expr, $fmadd:expr, $exp_sum:expr
    ) => {{
        let cap = $window.map_or($n, |w| (2 * w + 1).min($n));
        let mut scores = vec![0f32; cap];
        if let Some(tb) = $tree_bias {
            let mut tb_buf = vec![0f32; cap * $h];
            for r in 0..$rows {
                let i = $row_start + r;
                let (lo, hi) = match $window {
                    Some(w) if $n > 2 * w + 1 => (i.saturating_sub(w), (i + w + 1).min($n)),
                    _ => (0, $n),
                };
                let len = hi - lo;
                tb_buf[..len * $h].fill(0.0);
                for (idx, j) in (lo..hi).enumerate() {
                    let codes = super::trees::Scores::pair_codes(tb.nodes, tb.latest, i, j);
                    let row_b = &mut tb_buf[idx * $h..(idx + 1) * $h];
                    for code in codes {
                        let emb_row = tb.emb.row(code as i64);
                        for head in 0..$h {
                            row_b[head] += emb_row[head];
                        }
                    }
                }
                for head in 0..$h {
                    let qh = &$q[head * $n * $s..(head + 1) * $n * $s];
                    let kh = &$k[head * $n * $s..(head + 1) * $n * $s];
                    let vh = &$v[head * $n * $s..(head + 1) * $n * $s];
                    let qi = &qh[i * $s..(i + 1) * $s];
                    let mut top = f32::NEG_INFINITY;
                    for (idx, j) in (lo..hi).enumerate() {
                        let sc = $dot(qi, &kh[j * $s..(j + 1) * $s]) * $scale + tb_buf[idx * $h + head];
                        scores[idx] = sc;
                        if sc > top {
                            top = sc;
                        }
                    }
                    let total = $exp_sum(&mut scores[..len], top);
                    let inv = total.recip();
                    let dst = &mut $dst_chunk[r * $d + head * $s..r * $d + (head + 1) * $s];
                    for (idx, &w) in scores[..len].iter().enumerate() {
                        let p = w * inv;
                        if p != 0.0 {
                            let vj = &vh[(lo + idx) * $s..(lo + idx + 1) * $s];
                            $fmadd(dst, vj, p);
                        }
                    }
                }
            }
        } else {
            for head in 0..$h {
                let qh = &$q[head * $n * $s..(head + 1) * $n * $s];
                let kh = &$k[head * $n * $s..(head + 1) * $n * $s];
                let vh = &$v[head * $n * $s..(head + 1) * $n * $s];
                for r in 0..$rows {
                    let i = $row_start + r;
                    let (lo, hi) = match $window {
                        Some(w) if $n > 2 * w + 1 => (i.saturating_sub(w), (i + w + 1).min($n)),
                        _ => (0, $n),
                    };
                    let len = hi - lo;
                    let qi = &qh[i * $s..(i + 1) * $s];
                    let mut top = f32::NEG_INFINITY;
                    for (idx, j) in (lo..hi).enumerate() {
                        let sc = $dot(qi, &kh[j * $s..(j + 1) * $s]) * $scale;
                        scores[idx] = sc;
                        if sc > top {
                            top = sc;
                        }
                    }
                    let total = $exp_sum(&mut scores[..len], top);
                    let inv = total.recip();
                    let dst = &mut $dst_chunk[r * $d + head * $s..r * $d + (head + 1) * $s];
                    for (idx, &w) in scores[..len].iter().enumerate() {
                        let p = w * inv;
                        if p != 0.0 {
                            let vj = &vh[(lo + idx) * $s..(lo + idx + 1) * $s];
                            $fmadd(dst, vj, p);
                        }
                    }
                }
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn full_attn_chunk_avx2(
    row_start: usize,
    rows: usize,
    n: usize,
    h: usize,
    s: usize,
    d: usize,
    scale: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    window: Option<usize>,
    tree_bias: Option<&TreeAttnBias<'_>>,
    dst_chunk: &mut [f32],
) {
    full_attn_body!(
        row_start,
        rows,
        n,
        h,
        s,
        d,
        scale,
        q,
        k,
        v,
        window,
        tree_bias,
        dst_chunk,
        dot4_avx2,
        fmadd_scaled_avx2,
        exp_sum_avx2
    );
}

#[allow(clippy::too_many_arguments)]
fn full_attn_chunk(
    row_start: usize,
    rows: usize,
    n: usize,
    h: usize,
    s: usize,
    d: usize,
    scale: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    window: Option<usize>,
    tree_bias: Option<&TreeAttnBias<'_>>,
    dst_chunk: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2+FMA availability checked above.
        unsafe {
            full_attn_chunk_avx2(
                row_start, rows, n, h, s, d, scale, q, k, v, window, tree_bias, dst_chunk,
            );
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    full_attn_body!(
        row_start,
        rows,
        n,
        h,
        s,
        d,
        scale,
        q,
        k,
        v,
        window,
        tree_bias,
        dst_chunk,
        dot4_wasm,
        fmadd_scaled_wasm
    );
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    full_attn_body!(
        row_start,
        rows,
        n,
        h,
        s,
        d,
        scale,
        q,
        k,
        v,
        window,
        tree_bias,
        dst_chunk,
        dot4_scalar,
        fmadd_scaled_scalar,
        exp_sum_scalar
    );
}

/// Self-attention layer (`Templates` global when `window.is_none()`, `Construct` windowed when `window.is_some()`).
fn run_full_layer(
    layer: &TransformerLayer,
    x: &mut [f32],
    n: usize,
    rope: Option<(&[f32], &[f32])>,
    window: Option<usize>,
    tree_bias: Option<&TreeAttnBias<'_>>,
    threads: usize,
    scratch: &mut LayerScratch,
) {
    let d = layer.norm1.w.len();
    let h = layer.heads;
    let s = layer.head_dim;
    let scale = (s as f32).sqrt().recip();
    prepare_qkv(layer, x, n, rope, threads, scratch);
    ensure_len(&mut scratch.attn, n * d);
    scratch.attn.fill(0.0);
    let eff_span = window.map_or(n, |w| (2 * w + 1).min(n));
    #[cfg(not(target_arch = "wasm32"))]
    let workers = if threads > 1 && n >= 128 && n * eff_span >= 16_384 {
        threads.min(n / 64).max(1)
    } else {
        1
    };
    #[cfg(not(target_arch = "wasm32"))]
    if workers > 1 {
        let chunk_rows = n.div_ceil(workers);
        let (q_ref, k_ref, v_ref) = (&scratch.q, &scratch.k, &scratch.v);
        std::thread::scope(|scope| {
            for (t, out_chunk) in scratch.attn.chunks_mut(chunk_rows * d).enumerate() {
                let row_start = t * chunk_rows;
                let rows = out_chunk.len() / d;
                scope.spawn(move || {
                    full_attn_chunk(
                        row_start, rows, n, h, s, d, scale, q_ref, k_ref, v_ref, window,
                        tree_bias, out_chunk,
                    );
                });
            }
        });
    } else {
        full_attn_chunk(
            0, n, n, h, s, d, scale, &scratch.q, &scratch.k, &scratch.v, window, tree_bias,
            &mut scratch.attn,
        );
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = eff_span;
        full_attn_chunk(
            0, n, n, h, s, d, scale, &scratch.q, &scratch.k, &scratch.v, window, tree_bias,
            &mut scratch.attn,
        );
    }
    ensure_len(&mut scratch.projected, n * d);
    layer.out.forward_into(&scratch.attn, n, &mut scratch.projected, threads);
    for (dst, &src) in x.iter_mut().zip(&scratch.projected) {
        *dst += src;
    }
    feed_residual(layer, x, n, threads, scratch);
}

/// Precompute 2D relative layout features `[B * blk * 3*blk, 7]` and validity mask for `SpatialBlockLayer`.
fn spatial_window_features(
    valid: &[bool],
    boxes: &[f32],
    pages: &[i64],
    blk: usize,
) -> (Vec<f32>, Vec<bool>) {
    let n = valid.len();
    let blocks = n / blk;
    let kw = 3 * blk;
    let total = n * kw;
    let mut feats = vec![0f32; total * 7];
    let mut seen = vec![false; total];
    for b in 0..blocks {
        for r in 0..blk {
            let qi = b * blk + r;
            let row_off = qi * kw;
            let (ax0, ay0, ax1, ay1) = (
                boxes[qi * 4],
                boxes[qi * 4 + 1],
                boxes[qi * 4 + 2],
                boxes[qi * 4 + 3],
            );
            let q_page = pages[qi];
            let ay = 0.5 * (ay0 + ay1);
            let ah = (ay1 - ay0).max(1e-3);
            let aw = ax1 - ax0;
            let mut fill_pair = |col_idx: usize, ki: usize| {
                seen[col_idx] = true;
                let (bx0, by0, bx1, by1, k_page) = (
                    boxes[ki * 4],
                    boxes[ki * 4 + 1],
                    boxes[ki * 4 + 2],
                    boxes[ki * 4 + 3],
                    pages[ki],
                );
                let by = 0.5 * (by0 + by1);
                let same_page = if q_page >= 0 && q_page == k_page {
                    1.0
                } else {
                    0.0
                };
                let bh = (by1 - by0).max(1e-3);
                let href = ah.max(bh);
                let same_y = same_page * if (by - ay).abs() < 0.5 * href { 1.0 } else { 0.0 };
                let same_x0 = same_page * if (bx0 - ax0).abs() < 0.015 { 1.0 } else { 0.0 };
                let x_ov = same_page * (ax1.min(bx1) - ax0.max(bx0)).max(0.0)
                    / aw.max(bx1 - bx0).max(1e-3);
                let f = &mut feats[col_idx * 7..(col_idx + 1) * 7];
                f[0] = (bx0 - ax0).clamp(-1.0, 1.0);
                f[1] = (bx1 - ax1).clamp(-1.0, 1.0);
                f[2] = ((by - ay) / href).clamp(-8.0, 8.0) / 8.0;
                f[3] = same_y;
                f[4] = same_x0;
                f[5] = x_ov;
                f[6] = same_page;
            };
            if b > 0 {
                let base_k = (b - 1) * blk;
                for c in 0..blk {
                    let ki = base_k + c;
                    if valid[ki] {
                        fill_pair(row_off + c, ki);
                    }
                }
            }
            {
                let base_k = b * blk;
                for c in 0..blk {
                    let ki = base_k + c;
                    if valid[ki] || c == r {
                        fill_pair(row_off + blk + c, ki);
                    }
                }
            }
            if b + 1 < blocks {
                let base_k = (b + 1) * blk;
                for c in 0..blk {
                    let ki = base_k + c;
                    if valid[ki] {
                        fill_pair(row_off + 2 * blk + c, ki);
                    }
                }
            }
        }
    }
    (feats, seen)
}

macro_rules! block_attn_body {
    (
        $b_start:expr, $b_end:expr, $n:expr, $blk:expr, $blocks:expr, $h:expr, $s:expr, $d:expr,
        $scale:expr, $q:expr, $k:expr, $v:expr, $bias:expr, $seen:expr, $dst_chunk:expr, $dot:expr, $fmadd:expr, $exp_sum:expr
    ) => {{
        let kw = 3 * $blk;
        let mut scores = vec![0f32; kw];
        for b in $b_start..$b_end {
            let local_b = b - $b_start;
            let has_prev = b > 0;
            let has_next = b + 1 < $blocks;
            let k_prev = if has_prev { (b - 1) * $blk } else { 0 };
            let k_cur = b * $blk;
            let k_next = if has_next { (b + 1) * $blk } else { 0 };
            let block_seen = if $bias.is_none() {
                Some(&$seen[b * kw..(b + 1) * kw])
            } else {
                None
            };
            for head in 0..$h {
                let qh = &$q[head * $n * $s..(head + 1) * $n * $s];
                let kh = &$k[head * $n * $s..(head + 1) * $n * $s];
                let vh = &$v[head * $n * $s..(head + 1) * $n * $s];
                for r in 0..$blk {
                    let qi_idx = b * $blk + r;
                    let local_row = local_b * $blk + r;
                    let qi = &qh[qi_idx * $s..(qi_idx + 1) * $s];
                    let mut top = f32::NEG_INFINITY;
                    if let Some(b_mat) = $bias {
                        let row_seen = &$seen[qi_idx * kw..(qi_idx + 1) * kw];
                        let row_bias = qi_idx * kw * $h + head;
                        if has_prev {
                            for c in 0..$blk {
                                let raw_b = b_mat[row_bias + c * $h];
                                let sc = if row_seen[c] {
                                    let kj = k_prev + c;
                                    $dot(qi, &kh[kj * $s..(kj + 1) * $s]) * $scale + raw_b
                                } else {
                                    raw_b
                                };
                                scores[c] = sc;
                                if sc > top {
                                    top = sc;
                                }
                            }
                        } else {
                            for c in 0..$blk {
                                let sc = b_mat[row_bias + c * $h];
                                scores[c] = sc;
                                if sc > top {
                                    top = sc;
                                }
                            }
                        }
                        for c in 0..$blk {
                            let ci = $blk + c;
                            let raw_b = b_mat[row_bias + ci * $h];
                            let sc = if row_seen[ci] {
                                let kj = k_cur + c;
                                $dot(qi, &kh[kj * $s..(kj + 1) * $s]) * $scale + raw_b
                            } else {
                                raw_b
                            };
                            scores[ci] = sc;
                            if sc > top {
                                top = sc;
                            }
                        }
                        if has_next {
                            for c in 0..$blk {
                                let ci = 2 * $blk + c;
                                let raw_b = b_mat[row_bias + ci * $h];
                                let sc = if row_seen[ci] {
                                    let kj = k_next + c;
                                    $dot(qi, &kh[kj * $s..(kj + 1) * $s]) * $scale + raw_b
                                } else {
                                    raw_b
                                };
                                scores[ci] = sc;
                                if sc > top {
                                    top = sc;
                                }
                            }
                        } else {
                            for c in 2 * $blk..kw {
                                let sc = b_mat[row_bias + c * $h];
                                scores[c] = sc;
                                if sc > top {
                                    top = sc;
                                }
                            }
                        }
                    } else {
                        let b_seen = block_seen.unwrap();
                        if has_prev {
                            for c in 0..$blk {
                                let sc = if b_seen[c] {
                                    let kj = k_prev + c;
                                    $dot(qi, &kh[kj * $s..(kj + 1) * $s]) * $scale
                                } else {
                                    f32::NEG_INFINITY
                                };
                                scores[c] = sc;
                                if sc > top {
                                    top = sc;
                                }
                            }
                        } else {
                            scores[..$blk].fill(f32::NEG_INFINITY);
                        }
                        for c in 0..$blk {
                            let ci = $blk + c;
                            let sc = if b_seen[ci] {
                                let kj = k_cur + c;
                                $dot(qi, &kh[kj * $s..(kj + 1) * $s]) * $scale
                            } else {
                                f32::NEG_INFINITY
                            };
                            scores[ci] = sc;
                            if sc > top {
                                top = sc;
                            }
                        }
                        if has_next {
                            for c in 0..$blk {
                                let ci = 2 * $blk + c;
                                let sc = if b_seen[ci] {
                                    let kj = k_next + c;
                                    $dot(qi, &kh[kj * $s..(kj + 1) * $s]) * $scale
                                } else {
                                    f32::NEG_INFINITY
                                };
                                scores[ci] = sc;
                                if sc > top {
                                    top = sc;
                                }
                            }
                        } else {
                            scores[2 * $blk..kw].fill(f32::NEG_INFINITY);
                        }
                    }
                    if top.is_finite() {
                        let total = $exp_sum(&mut scores, top);
                        let inv = total.recip();
                        let dst = &mut $dst_chunk[local_row * $d + head * $s..local_row * $d + (head + 1) * $s];
                        if has_prev {
                            for (c, &w) in scores[..$blk].iter().enumerate() {
                                let p = w * inv;
                                if p != 0.0 {
                                    $fmadd(dst, &vh[(k_prev + c) * $s..(k_prev + c + 1) * $s], p);
                                }
                            }
                        }
                        for (c, &w) in scores[$blk..2 * $blk].iter().enumerate() {
                            let p = w * inv;
                            if p != 0.0 {
                                $fmadd(dst, &vh[(k_cur + c) * $s..(k_cur + c + 1) * $s], p);
                            }
                        }
                        if has_next {
                            for (c, &w) in scores[2 * $blk..kw].iter().enumerate() {
                                let p = w * inv;
                                if p != 0.0 {
                                    $fmadd(dst, &vh[(k_next + c) * $s..(k_next + c + 1) * $s], p);
                                }
                            }
                        }
                    }
                }
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn block_attn_chunk_avx2(
    b_start: usize,
    b_end: usize,
    n: usize,
    blk: usize,
    blocks: usize,
    h: usize,
    s: usize,
    d: usize,
    scale: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bias: Option<&[f32]>,
    seen: &[bool],
    dst_chunk: &mut [f32],
) {
    block_attn_body!(
        b_start,
        b_end,
        n,
        blk,
        blocks,
        h,
        s,
        d,
        scale,
        q,
        k,
        v,
        bias,
        seen,
        dst_chunk,
        dot4_avx2,
        fmadd_scaled_avx2,
        exp_sum_avx2
    );
}

#[allow(clippy::too_many_arguments)]
fn block_attn_chunk(
    b_start: usize,
    b_end: usize,
    n: usize,
    blk: usize,
    blocks: usize,
    h: usize,
    s: usize,
    d: usize,
    scale: f32,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bias: Option<&[f32]>,
    seen: &[bool],
    dst_chunk: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2+FMA availability checked above.
        unsafe {
            block_attn_chunk_avx2(
                b_start, b_end, n, blk, blocks, h, s, d, scale, q, k, v, bias, seen, dst_chunk,
            );
        }
        return;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    block_attn_body!(
        b_start,
        b_end,
        n,
        blk,
        blocks,
        h,
        s,
        d,
        scale,
        q,
        k,
        v,
        bias,
        seen,
        dst_chunk,
        dot4_wasm,
        fmadd_scaled_wasm
    );
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    block_attn_body!(
        b_start,
        b_end,
        n,
        blk,
        blocks,
        h,
        s,
        d,
        scale,
        q,
        k,
        v,
        bias,
        seen,
        dst_chunk,
        dot4_scalar,
        fmadd_scaled_scalar,
        exp_sum_scalar
    );
}

/// Block-local transformer layer for both `Detect` (`spatial_bias` over `3*blk`) and `Order` (`valid` mask over `3*blk`).
fn run_block_layer(
    layer: &TransformerLayer,
    x: &mut [f32],
    n: usize,
    blk: usize,
    rope: (&[f32], &[f32]),
    feats: Option<&[f32]>,
    seen: &[bool],
    threads: usize,
    scratch: &mut LayerScratch,
) {
    let d = layer.norm1.w.len();
    let h = layer.heads;
    let s = layer.head_dim;
    let scale = (s as f32).sqrt().recip();
    let kw = 3 * blk;
    let blocks = n / blk;
    prepare_qkv(layer, x, n, Some(rope), threads, scratch);

    let bias = layer.spatial_bias.as_ref().zip(feats).map(|(sb, f)| {
        let f_dim = sb.inp;
        let total = n * kw;
        let active: usize = seen.iter().filter(|&&ok| ok).count();
        if active == total {
            return sb.forward(f, total, threads);
        }
        let mut b = vec![-1e4f32; total * h];
        if active > 0 {
            let mut packed_f = Vec::with_capacity(active * f_dim);
            for (idx, &ok) in seen.iter().enumerate() {
                if ok {
                    packed_f.extend_from_slice(&f[idx * f_dim..(idx + 1) * f_dim]);
                }
            }
            let active_b = sb.forward(&packed_f, active, threads);
            let mut src_idx = 0usize;
            for (idx, &ok) in seen.iter().enumerate() {
                if ok {
                    b[idx * h..(idx + 1) * h]
                        .copy_from_slice(&active_b[src_idx * h..(src_idx + 1) * h]);
                    src_idx += 1;
                }
            }
        }
        b
    });

    ensure_len(&mut scratch.attn, n * d);
    scratch.attn.fill(0.0);
    let bias_ref = bias.as_deref();
    #[cfg(not(target_arch = "wasm32"))]
    let workers = if threads > 1 && blocks >= 16 {
        threads.min(blocks / 8).max(1)
    } else {
        1
    };
    #[cfg(not(target_arch = "wasm32"))]
    if workers > 1 {
        let chunk_blocks = blocks.div_ceil(workers);
        let (q_ref, k_ref, v_ref) = (&scratch.q, &scratch.k, &scratch.v);
        std::thread::scope(|scope| {
            for (t, out_chunk) in scratch.attn.chunks_mut(chunk_blocks * blk * d).enumerate() {
                let b_start = t * chunk_blocks;
                let b_end = b_start + out_chunk.len() / (blk * d);
                scope.spawn(move || {
                    block_attn_chunk(
                        b_start, b_end, n, blk, blocks, h, s, d, scale, q_ref, k_ref, v_ref,
                        bias_ref, seen, out_chunk,
                    );
                });
            }
        });
    } else {
        block_attn_chunk(
            0, blocks, n, blk, blocks, h, s, d, scale, &scratch.q, &scratch.k, &scratch.v,
            bias_ref, seen, &mut scratch.attn,
        );
    }
    #[cfg(target_arch = "wasm32")]
    block_attn_chunk(
        0, blocks, n, blk, blocks, h, s, d, scale, &scratch.q, &scratch.k, &scratch.v, bias_ref,
        seen, &mut scratch.attn,
    );
    ensure_len(&mut scratch.projected, n * d);
    layer.out.forward_into(&scratch.attn, n, &mut scratch.projected, threads);
    for (dst, &src) in x.iter_mut().zip(&scratch.projected) {
        *dst += src;
    }
    feed_residual(layer, x, n, threads, scratch);
}

#[inline(always)]
fn relu(v: &mut [f32]) {
    for x in v {
        *x = x.max(0.0);
    }
}

#[inline(always)]
fn silu(v: &mut [f32]) {
    for x in v {
        *x = *x / (1.0 + (-*x).exp());
    }
}

fn delta_boxes(a: [f32; 4], b: [f32; 4], out: &mut [f32]) {
    let wa = (a[2] - a[0]).max(1e-3);
    let ha = (a[3] - a[1]).max(1e-3);
    let wb = (b[2] - b[0]).max(1e-3);
    let hb = (b[3] - b[1]).max(1e-3);
    let xa = 0.5 * (a[0] + a[2]);
    let ya = 0.5 * (a[1] + a[3]);
    let xb = 0.5 * (b[0] + b[2]);
    let yb = 0.5 * (b[1] + b[3]);
    out[0] = (xa - xb) / wa;
    out[1] = (ya - yb) / ha;
    out[2] = (wa / wb).ln();
    out[3] = (ha / hb).ln();
    out[4] = (xb - xa) / wb;
    out[5] = (yb - ya) / hb;
}

fn box_measures(a: [f32; 4], b: [f32; 4], out: &mut [f32]) {
    let u = [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ];
    delta_boxes(a, b, &mut out[0..6]);
    delta_boxes(a, u, &mut out[6..12]);
    delta_boxes(b, u, &mut out[12..18]);
    for v in &mut out[..18] {
        *v = v.clamp(-20.0, 20.0);
    }
}

impl Net {
    /// Load DOC neural weights from safetensors tensors according to `meta`.
    pub fn from_tensors(tensors: &HashMap<String, Tensor>, meta: &Meta) -> Result<Self, String> {
        let templates_layers = meta.template_layers_or(tensors);
        let page_layers = (0..)
            .take_while(|i| tensors.contains_key(&format!("pages.encoder.{i}.norm1.w")))
            .count();
        let order_layers = meta.order_layers_or(tensors);
        let tree_layers = meta.tree_layers_or(tensors);
        let tok_seq = tensors
            .contains_key("detect.tok_seq.proj.w_q")
            .then(|| TokenSeqNet::load(tensors, "detect.tok_seq"))
            .transpose()?;
        if meta.tok_seq_dim > 0 && tok_seq.as_ref().is_none_or(|t| t.hidden != meta.tok_seq_dim) {
            return Err(format!("doc.safetensors tok_seq_dim={} mismatch", meta.tok_seq_dim));
        }
        let detect = DetectNet {
            text0: Linear::load(tensors, "detect.text.0")?,
            text2: LayerNorm::load(tensors, "detect.text.2")?,
            tok_seq,
            pos0: Linear::load(tensors, "detect.position.0")?,
            pos2: Linear::load(tensors, "detect.position.2")?,
            pos4: LayerNorm::load(tensors, "detect.position.4")?,
            look0: Linear::load(tensors, "detect.look.0")?,
            look2: LayerNorm::load(tensors, "detect.look.2")?,
            anchor: Embedding::load(tensors, "detect.anchor")?,
            decided0: Linear::load(tensors, "detect.decided.0")?,
            decided2: LayerNorm::load(tensors, "detect.decided.2")?,
            fuse: Linear::load(tensors, "detect.fuse")?,
            pre: Meta::load_detect_stack(tensors, "detect.pre")?,
            post: Meta::load_detect_stack(tensors, "detect.post")?,
            trans_geom0: Linear::load(tensors, "detect.trans_geom.0")?,
            trans_geom2: Linear::load(tensors, "detect.trans_geom.2")?,
            trans_fuse0: LayerNorm::load(tensors, "detect.trans_fuse.0")?,
            trans_fuse1: Linear::load(tensors, "detect.trans_fuse.1")?,
            trans_fuse3: Linear::load(tensors, "detect.trans_fuse.3")?,
            succ_q: Linear::load(tensors, "detect.successor.q")?,
            succ_k: Linear::load(tensors, "detect.successor.k")?,
            succ_r0: Linear::load(tensors, "detect.successor.r.0")?,
            succ_r2: Linear::load(tensors, "detect.successor.r.2")?,
            pred_q: Linear::load(tensors, "detect.predecessor.q")?,
            pred_k: Linear::load(tensors, "detect.predecessor.k")?,
            pred_r0: Linear::load(tensors, "detect.predecessor.r.0")?,
            pred_r2: Linear::load(tensors, "detect.predecessor.r.2")?,
            role: Linear::load(tensors, "detect.role")?,
            role_crf: tensors.get("detect.role_crf").map(Tensor::f32s),
            role_crf_start: tensors.get("detect.role_crf_start").map(Tensor::f32s),
            flags: Linear::load(tensors, "detect.flags")?,
            table_col: Linear::load(tensors, "detect.table_col")?,
            speaker: Linear::load(tensors, "detect.speaker")?,
        };
        if meta.has_role_crf
            && (detect.role_crf.as_ref().is_none_or(|t| t.len() != meta.classes * meta.classes)
                || detect.role_crf_start.as_ref().is_none_or(|t| t.len() != meta.classes))
        {
            return Err("doc.safetensors missing or mismatched detect.role_crf tensors".to_owned());
        }
        let templates = TemplatesNet {
            row0: Linear::load(tensors, "templates.row.0")?,
            row2: LayerNorm::load(tensors, "templates.row.2")?,
            pool: Linear::load(tensors, "templates.pool")?,
            encoder: (0..templates_layers)
                .map(|i| TransformerLayer::load(tensors, &format!("templates.encoder.{i}"), false))
                .collect::<Result<Vec<_>, _>>()?,
            back0: Linear::load(tensors, "templates.back.0")?,
            back1: LayerNorm::load(tensors, "templates.back.1")?,
        };
        let pages = (page_layers > 0)
            .then(|| PagesNet::load(tensors, page_layers))
            .transpose()?;
        if meta.page_layers > 0 && pages.as_ref().is_none_or(|p| p.encoder.len() != meta.page_layers) {
            return Err(format!("doc.safetensors page_layers={} mismatch", meta.page_layers));
        }
        let doc_ctx = tensors
            .contains_key("order.doc_ctx.0.w")
            .then(|| DocCtxNet::load(tensors))
            .transpose()?;
        if meta.order_doc_ctx && doc_ctx.is_none() {
            return Err("doc.safetensors missing order.doc_ctx tensors".to_owned());
        }
        let global_blocks_layers = (0..)
            .take_while(|i| tensors.contains_key(&format!("order.global_blocks.encoder.{i}.norm1.w")))
            .count();
        let global_blocks = (global_blocks_layers > 0)
            .then(|| GlobalBlocksNet::load(tensors, global_blocks_layers))
            .transpose()?;
        if meta.order_global_layers > 0
            && global_blocks.as_ref().is_none_or(|g| g.encoder.len() != meta.order_global_layers)
        {
            return Err(format!(
                "doc.safetensors order_global_layers={} mismatch",
                meta.order_global_layers
            ));
        }
        let geom = tensors
            .contains_key("order.geom.w_q")
            .then(|| Linear::load(tensors, "order.geom"))
            .transpose()?;
        if meta.order_geom && geom.is_none() {
            return Err("doc.safetensors missing order.geom tensors".to_owned());
        }
        let far_of = |name: &str| meta.order_far.get(name).copied().unwrap_or(0.0);
        let order = OrderNet {
            pool0: Linear::load(tensors, "order.pool.0")?,
            pool2: Linear::load(tensors, "order.pool.2")?,
            role0: Embedding::load(tensors, "order.role.0")?,
            role2: LayerNorm::load(tensors, "order.role.2")?,
            fuse: Linear::load(tensors, "order.fuse")?,
            geom,
            encoder: (0..order_layers)
                .map(|i| TransformerLayer::load(tensors, &format!("order.encoder.{i}"), false))
                .collect::<Result<Vec<_>, _>>()?,
            doc_ctx,
            global_blocks,
            goes_on: PairHeadNet::load(tensors, "order.goes_on", meta.order_link_dim, far_of("goes_on"))?,
            note_of: PairHeadNet::load(tensors, "order.note_of", meta.order_link_dim, far_of("note_of"))?,
            successor: PairHeadNet::load(tensors, "order.successor", meta.order_link_dim, far_of("successor"))?,
            role_head: Linear::load(tensors, "order.role_head")?,
            start_head: Linear::load(tensors, "order.start_head")?,
            doc_kind_head: Linear::load(tensors, "order.doc_kind_head")?,
        };
        Ok(Self {
            detect,
            templates,
            pages,
            order,
            headings: ConstructNet::load(tensors, "headings", tree_layers)?,
            bodies: ConstructNet::load(tensors, "bodies", tree_layers)?,
        })
    }

    pub fn has_tok_seq(&self) -> bool {
        self.detect.tok_seq.is_some()
    }

    pub fn role_crf(&self) -> Option<(&[f32], &[f32])> {
        self.detect
            .role_crf
            .as_deref()
            .zip(self.detect.role_crf_start.as_deref())
    }

    /// Run Detect (`pre -> templates + pages -> post -> refine`) and line-head projections over `l_pad` padded lines,
    /// returning unpadded `n`-line outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn run_detect(
        &self,
        features: &[f32],
        text: &[f32],
        tok_vecs: &[f32],
        tok_counts: &[usize],
        boxes: &[f32],
        pages: &[i64],
        anchors: &[i64],
        t0: &[f32],
        valid: &[bool],
        templates: &[i64],
        rows: &[f32],
        n: usize,
        l_pad: usize,
        num_templates: usize,
        meta: &Meta,
        threads: usize,
    ) -> DetectOut {
        let d = meta.d;
        let det = &self.detect;
        let mut txt = det.text0.forward(text, l_pad, threads);
        relu(&mut txt);
        det.text2.forward_inplace(&mut txt);
        if let Some(ref ts) = det.tok_seq {
            let ts_delta = ts.forward(tok_vecs, tok_counts, n, d, threads);
            for (dst, &src) in txt[..n * d].iter_mut().zip(&ts_delta) {
                *dst += src;
            }
        }

        let mut pos_in = Vec::with_capacity(l_pad * 6);
        for b in boxes.chunks_exact(4) {
            pos_in.extend_from_slice(&[
                b[0],
                b[1],
                b[2],
                b[3],
                (b[2] - b[0]).max(0.0),
                (b[3] - b[1]).max(0.0),
            ]);
        }
        let mut pos = det.pos0.forward(&pos_in, l_pad, threads);
        relu(&mut pos);
        pos = det.pos2.forward(&pos, l_pad, threads);
        relu(&mut pos);
        det.pos4.forward_inplace(&mut pos);

        let mut lk = det.look0.forward(features, l_pad, threads);
        relu(&mut lk);
        det.look2.forward_inplace(&mut lk);

        let mut dec = det.decided0.forward(t0, l_pad, threads);
        relu(&mut dec);
        det.decided2.forward_inplace(&mut dec);

        let mut cat = Vec::with_capacity(l_pad * 5 * d);
        for i in 0..l_pad {
            cat.extend_from_slice(&txt[i * d..(i + 1) * d]);
            cat.extend_from_slice(&pos[i * d..(i + 1) * d]);
            cat.extend_from_slice(&lk[i * d..(i + 1) * d]);
            cat.extend_from_slice(det.anchor.row(anchors[i]));
            cat.extend_from_slice(&dec[i * d..(i + 1) * d]);
        }
        let mut u = det.fuse.forward(&cat, l_pad, threads);
        drop((txt, pos, lk, dec, cat));

        let blk = meta.line_block.max(1);
        let (cos, sin) = rotary(l_pad, det.pre[0].head_dim);
        let (feats, seen_2d) = spatial_window_features(valid, boxes, pages, blk);
        let mut scratch = LayerScratch::default();
        for layer in &det.pre {
            run_block_layer(
                layer,
                &mut u,
                l_pad,
                blk,
                (&cos, &sin),
                Some(&feats),
                &seen_2d,
                threads,
                &mut scratch,
            );
        }

        // Templates: scatter-mean over valid lines, transform stylesheet nodes, scatter back.
        let mut t_sum = vec![0f32; num_templates * d];
        let mut t_cnt = vec![0f32; num_templates];
        for i in 0..l_pad {
            if !valid[i] {
                continue;
            }
            let tid = templates[i].clamp(0, num_templates.saturating_sub(1) as i64) as usize;
            t_cnt[tid] += 1.0;
            let dst = &mut t_sum[tid * d..(tid + 1) * d];
            let src = &u[i * d..(i + 1) * d];
            for c in 0..d {
                dst[c] += src[c];
            }
        }
        for tid in 0..num_templates {
            let inv = t_cnt[tid].max(1.0).recip();
            for v in &mut t_sum[tid * d..(tid + 1) * d] {
                *v *= inv;
            }
        }
        let mut t_row = self.templates.row0.forward(rows, num_templates, threads);
        relu(&mut t_row);
        self.templates.row2.forward_inplace(&mut t_row);
        let mut t_node = self.templates.pool.forward(&t_sum, num_templates, threads);
        for (dst, &src) in t_node.iter_mut().zip(&t_row) {
            *dst += src;
        }
        for layer in &self.templates.encoder {
            run_full_layer(layer, &mut t_node, num_templates, None, None, None, threads, &mut scratch);
        }
        let page_delta = self.pages.as_ref().filter(|_| n > 0).map(|pnet| {
            let mut uniq_pages: Vec<i64> = pages[..n].to_vec();
            uniq_pages.sort_unstable();
            uniq_pages.dedup();
            let num_pages = uniq_pages.len();
            let mut band_sum = vec![0.0f32; num_pages * 3 * d];
            let mut band_cnt = vec![0.0f32; num_pages * 3];
            let mut line_slot = Vec::with_capacity(n);
            for i in 0..n {
                let uid = uniq_pages.binary_search(&pages[i]).expect("page in uniq");
                let ym = 0.5 * (boxes[i * 4 + 1] + boxes[i * 4 + 3]);
                let band = if ym < 0.15 { 0 } else if ym > 0.85 { 2 } else { 1 };
                let slot = uid * 3 + band;
                line_slot.push(slot);
                band_cnt[slot] += 1.0;
                let dst = &mut band_sum[slot * d..(slot + 1) * d];
                let src = &u[i * d..(i + 1) * d];
                for c in 0..d {
                    dst[c] += src[c];
                }
            }
            for (slot, &cnt) in band_cnt.iter().enumerate() {
                let inv = cnt.max(1.0).recip();
                for v in &mut band_sum[slot * d..(slot + 1) * d] {
                    *v *= inv;
                }
            }
            let mut p_nodes = pnet.in_proj0.forward(&band_sum, num_pages, threads);
            relu(&mut p_nodes);
            pnet.in_proj2.forward_inplace(&mut p_nodes);
            let (p_cos, p_sin) = rotary(num_pages, pnet.encoder[0].head_dim);
            let mut p_scratch = LayerScratch::default();
            for layer in &pnet.encoder {
                run_full_layer(
                    layer,
                    &mut p_nodes,
                    num_pages,
                    Some((&p_cos, &p_sin)),
                    None,
                    None,
                    threads,
                    &mut p_scratch,
                );
            }
            pnet.back0.forward_inplace(&mut p_nodes);
            let p_back = pnet.back1.forward(&p_nodes, num_pages, threads);
            (p_back, line_slot)
        });

        let mut t_back = self.templates.back0.forward(&t_node, num_templates, threads);
        self.templates.back1.forward_inplace(&mut t_back);
        for i in 0..l_pad {
            let tid = templates[i].clamp(0, num_templates.saturating_sub(1) as i64) as usize;
            let dst = &mut u[i * d..(i + 1) * d];
            let src = &t_back[tid * d..(tid + 1) * d];
            for c in 0..d {
                dst[c] += src[c];
            }
        }
        if let Some((p_back, line_slot)) = page_delta {
            for (i, &slot) in line_slot.iter().enumerate() {
                let dst = &mut u[i * d..(i + 1) * d];
                let src = &p_back[slot * d..(slot + 1) * d];
                for c in 0..d {
                    dst[c] += src[c];
                }
            }
        }

        for layer in &det.post {
            run_block_layer(
                layer,
                &mut u,
                l_pad,
                blk,
                (&cos, &sin),
                Some(&feats),
                &seen_2d,
                threads,
                &mut scratch,
            );
        }

        // Consecutive same-page transition refinement over real lines 0..n (matches `Detect.refine`).
        let mut geom = vec![0f32; n * 12];
        for i in 0..n {
            let step = |other: usize, mask: bool, forward: bool, dst: &mut [f32]| {
                if !mask {
                    return;
                }
                let (ax0, ay0, ax1, ay1) = (
                    boxes[i * 4],
                    boxes[i * 4 + 1],
                    boxes[i * 4 + 2],
                    boxes[i * 4 + 3],
                );
                let (bx0, by0, bx1, by1) = (
                    boxes[other * 4],
                    boxes[other * 4 + 1],
                    boxes[other * 4 + 2],
                    boxes[other * 4 + 3],
                );
                let wa = (ax1 - ax0).max(1e-3);
                let ha = (ay1 - ay0).max(1e-3);
                let wb = (bx1 - bx0).max(1e-3);
                let hb = (by1 - by0).max(1e-3);
                let href = ha.max(hb);
                let vgap = if forward { by0 - ay1 } else { ay0 - by1 };
                dst[0] = ((ax0 - bx0) / href).clamp(-10.0, 10.0) / 10.0;
                dst[1] = ((ax1 - bx1) / href).clamp(-10.0, 10.0) / 10.0;
                dst[2] = (vgap / href).clamp(-4.0, 8.0) / 4.0;
                dst[3] = (ha / hb).ln().clamp(-2.0, 2.0);
                dst[4] = (ax1.min(bx1) - ax0.max(bx0)).max(0.0) / wa.max(wb);
                dst[5] = 1.0;
            };
            let has_p = i > 0 && pages[i] == pages[i - 1] && pages[i] >= 0;
            let has_n = i + 1 < n && pages[i] == pages[i + 1] && pages[i] >= 0;
            step(i.saturating_sub(1), has_p, false, &mut geom[i * 12..i * 12 + 6]);
            step((i + 1).min(n - 1), has_n, true, &mut geom[i * 12 + 6..i * 12 + 12]);
        }
        let mut g = det.trans_geom0.forward(&geom, n, threads);
        silu(&mut g);
        g = det.trans_geom2.forward(&g, n, threads);

        let mut fuse_in = vec![0f32; n * 3 * d];
        for i in 0..n {
            let row = &mut fuse_in[i * 3 * d..(i + 1) * 3 * d];
            let xi = &u[i * d..(i + 1) * d];
            if i > 0 && pages[i] == pages[i - 1] && pages[i] >= 0 {
                let xp = &u[(i - 1) * d..i * d];
                for c in 0..d {
                    row[c] = xi[c] - xp[c];
                }
            }
            if i + 1 < n && pages[i] == pages[i + 1] && pages[i] >= 0 {
                let xn = &u[(i + 1) * d..(i + 2) * d];
                for c in 0..d {
                    row[d + c] = xn[c] - xi[c];
                }
            }
            row[2 * d..3 * d].copy_from_slice(&g[i * d..(i + 1) * d]);
        }
        det.trans_fuse0.forward_inplace(&mut fuse_in);
        let mut hidden = det.trans_fuse1.forward(&fuse_in, n, threads);
        silu(&mut hidden);
        let delta = det.trans_fuse3.forward(&hidden, n, threads);
        let mut states = u[..n * d].to_vec();
        for (dst, &src) in states.iter_mut().zip(&delta) {
            *dst += src;
        }

        let inv_sqrt = (meta.link_dim.max(1) as f32).sqrt().recip();
        let mut succ_q = det.succ_q.forward(&states, n, threads);
        let succ_k = det.succ_k.forward(&states, n, threads);
        let mut pred_q = det.pred_q.forward(&states, n, threads);
        let pred_k = det.pred_k.forward(&states, n, threads);
        for v in &mut succ_q {
            *v *= inv_sqrt;
        }
        for v in &mut pred_q {
            *v *= inv_sqrt;
        }
        DetectOut {
            role: det.role.forward(&states, n, threads),
            flags: det.flags.forward(&states, n, threads),
            succ_q,
            succ_k,
            pred_q,
            pred_k,
            table_col: det.table_col.forward(&states, n, threads),
            speaker: det.speaker.forward(&states, n, threads),
            states,
        }
    }

    /// Score local line-pair spatial compatibility (`successor` for `(i, j)`, `predecessor` for `(j, i)`).
    pub fn run_spatial(&self, boxes: &[f32], pair_i: &[i64], pair_j: &[i64]) -> (Vec<f32>, Vec<f32>) {
        let p = pair_i.len();
        if p == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut ms = vec![0f32; p * 18];
        let mut mp = vec![0f32; p * 18];
        let box_of = |idx: i64| {
            let k = idx as usize;
            [boxes[k * 4], boxes[k * 4 + 1], boxes[k * 4 + 2], boxes[k * 4 + 3]]
        };
        for at in 0..p {
            let ba = box_of(pair_i[at]);
            let bb = box_of(pair_j[at]);
            box_measures(ba, bb, &mut ms[at * 18..(at + 1) * 18]);
            box_measures(bb, ba, &mut mp[at * 18..(at + 1) * 18]);
        }
        let mut hs = self.detect.succ_r0.forward(&ms, p, 1);
        relu(&mut hs);
        let succ = self.detect.succ_r2.forward(&hs, p, 1);
        let mut hp = self.detect.pred_r0.forward(&mp, p, 1);
        relu(&mut hp);
        let pred = self.detect.pred_r2.forward(&hp, p, 1);
        (succ, pred)
    }

    /// Run Order encoder and pair heads over `padded` regions.
    #[allow(clippy::too_many_arguments)]
    pub fn run_order(
        &self,
        line_states: &[f32],
        line_region: &[i64],
        opener: &[f32],
        closer: &[f32],
        region_roles: &[i64],
        region_valid: &[bool],
        region_boxes: &[f32],
        region_pages: &[i64],
        goes_i: &[i64],
        goes_j: &[i64],
        note_i: &[i64],
        note_j: &[i64],
        note_match: &[bool],
        ord_i: &[i64],
        ord_j: &[i64],
        padded: usize,
        meta: &Meta,
        threads: usize,
    ) -> OrderOut {
        let d = meta.d;
        let od = meta.order_d();
        let ord = &self.order;
        let k = line_region.len();
        let mut pooled = vec![0f32; padded * d];
        if k > 0 {
            let mut h = ord.pool0.forward(line_states, k, threads);
            for v in &mut h {
                *v = v.tanh();
            }
            let alpha = ord.pool2.forward(&h, k, threads);
            let mut top = vec![-1e4f32; padded];
            for (at, &reg) in line_region.iter().enumerate() {
                let r = reg as usize;
                if alpha[at] > top[r] {
                    top[r] = alpha[at];
                }
            }
            let mut total = vec![0f32; padded];
            for (at, &reg) in line_region.iter().enumerate() {
                let r = reg as usize;
                let w = (alpha[at] - top[r]).exp();
                total[r] += w;
                let dst = &mut pooled[r * d..(r + 1) * d];
                let src = &line_states[at * d..(at + 1) * d];
                for c in 0..d {
                    dst[c] += w * src[c];
                }
            }
            for r in 0..padded {
                let inv = total[r].max(1e-9).recip();
                for v in &mut pooled[r * d..(r + 1) * d] {
                    *v *= inv;
                }
            }
        }

        let mut role_emb = vec![0f32; padded * od];
        for (i, &r) in region_roles.iter().enumerate() {
            role_emb[i * od..(i + 1) * od].copy_from_slice(ord.role0.row(r));
        }
        relu(&mut role_emb);
        ord.role2.forward_inplace(&mut role_emb);

        let mut fuse_in = Vec::with_capacity(padded * (3 * d + od));
        for i in 0..padded {
            fuse_in.extend_from_slice(&opener[i * d..(i + 1) * d]);
            fuse_in.extend_from_slice(&closer[i * d..(i + 1) * d]);
            fuse_in.extend_from_slice(&pooled[i * d..(i + 1) * d]);
            fuse_in.extend_from_slice(&role_emb[i * od..(i + 1) * od]);
        }
        let mut regions = ord.fuse.forward(&fuse_in, padded, threads);
        drop((pooled, role_emb, fuse_in));

        if let Some(ref geom_lin) = ord.geom {
            let mut geom_feats = vec![0.0f32; padded * 8];
            for i in 0..padded {
                if !region_valid[i] {
                    continue;
                }
                let bx0 = region_boxes[i * 4];
                let by0 = region_boxes[i * 4 + 1];
                let bx1 = region_boxes[i * 4 + 2];
                let by1 = region_boxes[i * 4 + 3];
                let same_p = i > 0
                    && region_valid[i - 1]
                    && region_pages[i] >= 0
                    && region_pages[i] == region_pages[i - 1];
                let same_n = i + 1 < padded
                    && region_valid[i + 1]
                    && region_pages[i] >= 0
                    && region_pages[i] == region_pages[i + 1];
                let dst = &mut geom_feats[i * 8..(i + 1) * 8];
                dst[0] = bx0;
                dst[1] = by0;
                dst[2] = bx1;
                dst[3] = by1;
                dst[4] = (by1 - by0).max(0.0);
                dst[5] = (bx1 - bx0).max(0.0);
                dst[6] = if same_p { 1.0 } else { 0.0 };
                dst[7] = if same_n { 1.0 } else { 0.0 };
            }
            let g_emb = geom_lin.forward(&geom_feats, padded, threads);
            for (i, &ok) in region_valid.iter().enumerate() {
                if !ok {
                    continue;
                }
                let dst = &mut regions[i * od..(i + 1) * od];
                let src = &g_emb[i * od..(i + 1) * od];
                for c in 0..od {
                    dst[c] += src[c];
                }
            }
        }

        let blk = meta.order_block.max(1);
        let blocks = padded / blk;
        let kw = 3 * blk;
        let mut block_seen = vec![false; blocks * kw];
        for b in 0..blocks {
            for c in 0..kw {
                block_seen[b * kw + c] = if c < blk {
                    b > 0 && region_valid[(b - 1) * blk + c]
                } else if c < 2 * blk {
                    region_valid[b * blk + (c - blk)]
                } else {
                    b + 1 < blocks && region_valid[(b + 1) * blk + (c - 2 * blk)]
                };
            }
        }
        let (cos, sin) = rotary(padded, ord.encoder[0].head_dim);
        let mid = ord.encoder.len() / 2;
        let mut scratch = LayerScratch::default();
        for (li, layer) in ord.encoder.iter().enumerate() {
            run_block_layer(
                layer,
                &mut regions,
                padded,
                blk,
                (&cos, &sin),
                None,
                &block_seen,
                threads,
                &mut scratch,
            );
            if li + 1 == mid {
                if let Some(ref doc_ctx) = ord.doc_ctx {
                    let valid_cnt = region_valid.iter().filter(|&&v| v).count();
                    if valid_cnt > 0 {
                        let mut summary = vec![0.0f32; 2 * od];
                        summary[od..2 * od].fill(-1e9f32);
                        for (i, &ok) in region_valid.iter().enumerate() {
                            if !ok {
                                continue;
                            }
                            let row = &regions[i * od..(i + 1) * od];
                            for c in 0..od {
                                summary[c] += row[c];
                                if row[c] > summary[od + c] {
                                    summary[od + c] = row[c];
                                }
                            }
                        }
                        let inv = (valid_cnt as f32).recip();
                        for c in 0..od {
                            summary[c] *= inv;
                        }
                        doc_ctx.ln0.forward_inplace(&mut summary);
                        let mut h = doc_ctx.lin1.forward(&summary, 1, 1);
                        silu(&mut h);
                        let delta = doc_ctx.lin3.forward(&h, 1, 1);
                        for (i, &ok) in region_valid.iter().enumerate() {
                            if !ok {
                                continue;
                            }
                            let dst = &mut regions[i * od..(i + 1) * od];
                            for c in 0..od {
                                dst[c] += delta[c];
                            }
                        }
                    }
                }
                if let Some(ref gb) = ord.global_blocks {
                    let mut blk_cnt = vec![0.0f32; blocks];
                    let mut blk_sum = vec![0.0f32; blocks * 2 * od];
                    for b in 0..blocks {
                        blk_sum[b * 2 * od + od..b * 2 * od + 2 * od].fill(-1e9f32);
                    }
                    for (i, &ok) in region_valid.iter().enumerate() {
                        if !ok {
                            continue;
                        }
                        let b = i / blk;
                        blk_cnt[b] += 1.0;
                        let row = &regions[i * od..(i + 1) * od];
                        let dst = &mut blk_sum[b * 2 * od..(b + 1) * 2 * od];
                        for c in 0..od {
                            dst[c] += row[c];
                            if row[c] > dst[od + c] {
                                dst[od + c] = row[c];
                            }
                        }
                    }
                    let active: Vec<usize> = (0..blocks).filter(|&b| blk_cnt[b] > 0.0).collect();
                    if !active.is_empty() {
                        let mut act_in = Vec::with_capacity(active.len() * 2 * od);
                        for &b in &active {
                            let inv = blk_cnt[b].recip();
                            let src = &mut blk_sum[b * 2 * od..(b + 1) * 2 * od];
                            for c in 0..od {
                                src[c] *= inv;
                            }
                            act_in.extend_from_slice(src);
                        }
                        gb.in_ln0.forward_inplace(&mut act_in);
                        let mut h = gb.in_lin1.forward(&act_in, active.len(), threads);
                        silu(&mut h);
                        let mut b_nodes = gb.in_lin3.forward(&h, active.len(), threads);
                        let (b_cos, b_sin) = rotary(active.len(), gb.encoder[0].head_dim);
                        for layer in &gb.encoder {
                            run_full_layer(
                                layer,
                                &mut b_nodes,
                                active.len(),
                                Some((&b_cos, &b_sin)),
                                None,
                                None,
                                threads,
                                &mut scratch,
                            );
                        }
                        gb.back_ln0.forward_inplace(&mut b_nodes);
                        let act_delta = gb.back_lin1.forward(&b_nodes, active.len(), threads);
                        let mut blk_delta = vec![0.0f32; blocks * od];
                        for (ai, &b) in active.iter().enumerate() {
                            blk_delta[b * od..(b + 1) * od]
                                .copy_from_slice(&act_delta[ai * od..(ai + 1) * od]);
                        }
                        for (i, &ok) in region_valid.iter().enumerate() {
                            if !ok {
                                continue;
                            }
                            let b = i / blk;
                            let dst = &mut regions[i * od..(i + 1) * od];
                            let src = &blk_delta[b * od..(b + 1) * od];
                            for c in 0..od {
                                dst[c] += src[c];
                            }
                        }
                    }
                }
            }
        }

        let run_pair = |head: &PairHeadNet, pi: &[i64], pj: &[i64], matches: Option<&[bool]>| {
            let scale = (head.link_dim.max(1) as f32).sqrt().recip();
            let mut q = head.q.forward(&regions, padded, threads);
            for v in &mut q {
                *v *= scale;
            }
            let k = head.k.forward(&regions, padded, threads);
            let p = pi.len();
            if p == 0 {
                return (q, k, Vec::new());
            }
            let mut feats = vec![0f32; p * 25];
            let mut near = vec![false; p];
            for at in 0..p {
                let i = pi[at] as usize;
                let j = pj[at] as usize;
                let matched = matches.is_some_and(|m| m[at]);
                near[at] = i.abs_diff(j) <= meta.order_window || matched;
                let row = &mut feats[at * 25..(at + 1) * 25];
                box_measures(
                    [
                        region_boxes[i * 4],
                        region_boxes[i * 4 + 1],
                        region_boxes[i * 4 + 2],
                        region_boxes[i * 4 + 3],
                    ],
                    [
                        region_boxes[j * 4],
                        region_boxes[j * 4 + 1],
                        region_boxes[j * 4 + 2],
                        region_boxes[j * 4 + 3],
                    ],
                    row,
                );
                let gap = (region_pages[j] - region_pages[i]).clamp(-1, 1);
                row[18 + (gap + 1) as usize] = 1.0;
                row[21] = (1.0 + i.abs_diff(j) as f32).ln() / 5.0;
                row[22] = if j > i {
                    1.0
                } else if j < i {
                    -1.0
                } else {
                    0.0
                };
                row[23] = if region_roles[i] == region_roles[j] {
                    1.0
                } else {
                    0.0
                };
                row[24] = if matched { 1.0 } else { 0.0 };
            }
            let mut h = head.r0.forward(&feats, p, threads);
            relu(&mut h);
            let mut r = head.r2.forward(&h, p, threads);
            for (at, val) in r.iter_mut().enumerate() {
                if !near[at] {
                    *val = head.far;
                }
            }
            (q, k, r)
        };

        let (goes_on_q, goes_on_k, goes_on_r) = run_pair(&ord.goes_on, goes_i, goes_j, None);
        let (note_of_q, note_of_k, note_of_r) =
            run_pair(&ord.note_of, note_i, note_j, Some(note_match));
        let (order_q, order_k, order_r) = run_pair(&ord.successor, ord_i, ord_j, None);

        OrderOut {
            goes_on_q,
            goes_on_k,
            goes_on_r,
            note_of_q,
            note_of_k,
            note_of_r,
            order_q,
            order_k,
            order_r,
            region_logits: ord.role_head.forward(&regions, padded, threads),
            region_start: ord.start_head.forward(&regions, padded, threads),
            region_doc_kind: ord.doc_kind_head.forward(&regions, padded, threads),
            regions,
        }
    }

    /// Run Construct (`headings` or `bodies`) over `h` tree nodes, returning unscaled parent/sibling QK + gap logits.
    #[allow(clippy::too_many_arguments)]
    pub fn run_construct(
        &self,
        tree: &ConstructNet,
        states: &[f32],
        opener_states: &[f32],
        heading_states: &[f32],
        nodes: Option<&super::trees::Nodes<'_>>,
        family: &[i64],
        value: &[i64],
        prefix: &[i64],
        x0: &[f32],
        size: &[f32],
        roles: &[i64],
        h: usize,
        threads: usize,
    ) -> ConstructOut {
        let mut geom_in = Vec::with_capacity(h * 4);
        for i in 0..h {
            geom_in.extend_from_slice(&[
                x0[i],
                size[i],
                if family[i] > 0 && value[i] == 1 {
                    1.0
                } else {
                    0.0
                },
                (prefix[i].clamp(0, 4) as f32) / 4.0,
            ]);
        }
        let geom = tree.node_geom.forward(&geom_in, h, threads);
        let enc = tree.enclosing.forward(heading_states, h, threads);
        let opener = tree.opener_proj.forward(opener_states, h, threads);
        let mut x = match &tree.in_proj {
            Some(proj) => proj.forward(states, h, threads),
            None => states.to_vec(),
        };
        let td = tree.node_geom.out;
        for i in 0..h {
            let role_e = tree.node_role.row(roles[i]);
            let fam_e = tree.node_fam.row(family[i]);
            let dst = &mut x[i * td..(i + 1) * td];
            for c in 0..td {
                dst[c] += role_e[c]
                    + fam_e[c]
                    + geom[i * td + c]
                    + enc[i * td + c]
                    + opener[i * td + c];
            }
        }
        let latest = tree
            .attn_bias
            .as_ref()
            .zip(nodes)
            .map(|_| super::trees::Scores::latest_of(family));
        let tree_bias = tree
            .attn_bias
            .as_ref()
            .zip(nodes)
            .zip(latest.as_deref())
            .map(|((emb, nodes), latest)| TreeAttnBias { nodes, latest, emb });
        let (cos, sin) = rotary(h, tree.layers[0].head_dim);
        let mut scratch = LayerScratch::default();
        for layer in &tree.layers {
            run_full_layer(
                layer,
                &mut x,
                h,
                Some((&cos, &sin)),
                Some(CONSTRUCT_WINDOW),
                tree_bias.as_ref(),
                threads,
                &mut scratch,
            );
        }
        ConstructOut {
            parent_q: tree.parent_q.forward(&x, h, threads),
            parent_k: tree.parent_k.forward(&x, h, threads),
            sibling_q: tree.sibling_q.forward(&x, h, threads),
            sibling_k: tree.sibling_k.forward(&x, h, threads),
            gap: tree.gap.forward(&x, h, threads),
        }
    }
}

impl Meta {
    fn load_detect_stack(
        tensors: &HashMap<String, Tensor>,
        stem: &str,
    ) -> Result<Vec<TransformerLayer>, String> {
        if tensors.contains_key(&format!("{stem}.0.norm1.w")) {
            (0..)
                .take_while(|i| tensors.contains_key(&format!("{stem}.{i}.norm1.w")))
                .map(|i| TransformerLayer::load(tensors, &format!("{stem}.{i}"), true))
                .collect()
        } else {
            Ok(vec![TransformerLayer::load(tensors, stem, true)?])
        }
    }

    fn template_layers_or(&self, tensors: &HashMap<String, Tensor>) -> usize {
        (0..)
            .take_while(|i| tensors.contains_key(&format!("templates.encoder.{i}.norm1.w")))
            .count()
    }

    fn order_layers_or(&self, tensors: &HashMap<String, Tensor>) -> usize {
        (0..)
            .take_while(|i| tensors.contains_key(&format!("order.encoder.{i}.norm1.w")))
            .count()
    }

    fn tree_layers_or(&self, tensors: &HashMap<String, Tensor>) -> usize {
        (0..)
            .take_while(|i| tensors.contains_key(&format!("headings.layers.{i}.norm1.w")))
            .count()
    }
}

/// Normalize each `width`-wide logit row into a probability distribution.
pub fn softmax_rows(values: &[f32], width: usize) -> Vec<f32> {
    values
        .chunks_exact(width)
        .flat_map(|row| {
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = row.iter().map(|x| (x - top).exp()).sum();
            row.iter().map(move |x| (x - top).exp() / total)
        })
        .collect()
}

