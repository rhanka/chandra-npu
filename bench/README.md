# bench/ — accuracy, throughput, NPU coverage

Three measurements (see `spec/SPEC_STUDY_CHANDRA_NPU.md` §7):

1. **Numerical equivalence** — NPU kernels vs the `candle` oracle (per block, then end-to-end). Blocking gate for L1–L3.
2. **Accuracy** — on a held-out set of **real invoices** + a French subset (CER / olmOCR-style metric). Drives the L4 quant gate.
3. **Throughput & coverage** — pages/s, tok/s, and the share of ops running on NPU vs CPU (target: 100% NPU by L5).

Harness: TypeScript (vitest) for orchestration + reporting, Rust for the numeric comparisons. No Python.
