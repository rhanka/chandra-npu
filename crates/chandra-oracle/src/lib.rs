//! `chandra-oracle` — Python-free numerical reference for Chandra 2.
//!
//! Reimplements Chandra 2's forward pass (Qwen3.5-VL vision tower + decoder)
//! on CPU with `candle`, to serve as the trusted reference for the numerical
//! equivalence gates of the XDNA 2 kernels (lots L1–L3). This replaces the
//! PyTorch oracle that a Python pipeline would normally provide.
//!
//! See `spec/SPEC_STUDY_CHANDRA_NPU.md` §3 (oracle) and §7 (tests).

/// Placeholder until the L0 candle forward lands.
pub const ROLE: &str = "numerical oracle (candle, CPU) — not a runtime path";
