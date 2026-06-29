//! `chandra-core` — Rust host runtime for Chandra 2 OCR on the AMD XDNA 2 NPU.
//!
//! Responsibilities (filled in lot by lot — see `spec/SPEC_STUDY_CHANDRA_NPU.md`):
//! - load weights from safetensors (Rust-native, no Python)
//! - INT8/W4 weight quantization (scales + rounding, in Rust)
//! - image preprocessing + tokenizer
//! - NPU session, KV-cache, autoregressive decode loop (FFI to C++/AIE kernels)
//!
//! No Python. No ONNX. The shipped inference path is NPU-only.

/// Crate version marker (placeholder until L0 lands real modules).
pub const SPEC: &str = "chandra-npu full-NPU (approach B) — see spec/SPEC_STUDY_CHANDRA_NPU.md";
