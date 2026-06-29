# kernels/ — XDNA 2 (AIE) kernels

C++/MLIR-AIE kernels for the AMD XDNA 2 NPU, driven from `chandra-core` (Rust) over FFI. This is the **only** non-TS/Rust code in the project, and the only path to "full-NPU" (0 CPU fallback).

Two kernel families (see `spec/SPEC_STUDY_CHANDRA_NPU.md` §3, §5):

- **Vision tower (ViT)** — patch-embed + image attention + MLP. Lot **L1** (make-or-break: little public precedent for ViT attention on AIE).
- **Decoder (Qwen3.5)** — attention + MLP + real-RoPE (mining `kog`'s Spike A patch) + KV-cache. Lot **L2**.

## Toolchain (required, not yet installed on this machine as of 2026-06-29)

Needs the AMD AIE developer toolchain (MLIR-AIE / Peano / `aiecc`) and XRT. The NPU device (`/dev/accel0`) and FastFlowLM (`/opt/fastflowlm`) are present, but the kernel **compiler** is not. Installing it (possibly licensed AMD installer) is a hard dependency for L1+ and is tracked as risk **R2**.
