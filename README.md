# chandra-npu

**Run [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2) end-to-end on the AMD XDNA 2 NPU** (Ryzen AI Max+ 395 "Strix Halo") — a **TypeScript + Rust**, Python-free, ONNX-free OCR runtime that outputs Markdown/JSON with layout via an OpenAI-compatible API.

> Status: **early, iterative.** This is a research-grade effort to put a vision-language OCR model fully on the XDNA 2 NPU — something no public runtime does today (FastFlowLM / Lemonade run text decoders only). See [`spec/SPEC_STUDY_CHANDRA_NPU.md`](spec/SPEC_STUDY_CHANDRA_NPU.md) for the full design.

## Why

Cloud OCR (e.g. Mistral OCR) is costly at scale. Chandra 2 is the strongest open-weights OCR model on the only independent French benchmark, and the target hardware already sits on the desk — but its NPU is unused for vision models. `chandra-npu` closes that gap.

## Design at a glance

- **Approach:** full-NPU (vision encoder **and** decoder on XDNA 2), no iGPU/CPU in the shipped runtime.
- **Languages:** TypeScript (server) + Rust (host runtime, weights, quant, oracle). C++/MLIR-AIE only for the XDNA 2 kernels. **No Python, no ONNX.**
- **Runtime path:** native kernels (FastFlowLM-style), not ONNX/Vitis AI EP.
- **Oracle:** [`candle`](https://github.com/huggingface/candle) (Rust, CPU) as the Python-free numerical reference.

## Layout

```
spec/      design study (start here)
crates/    Rust — chandra-core (runtime), chandra-oracle (candle reference)
kernels/   C++/MLIR-AIE — XDNA 2 kernels (ViT + Qwen3.5 decoder)
server/    TypeScript — OpenAI-compatible OCR endpoint
bench/     accuracy + throughput + NPU-coverage harness
```

## Status / roadmap (lots)

L0 candle oracle · **L1 vision-tower AIE kernels (make-or-break)** · L2 decoder kernels + KV-cache · L3 e2e on NPU · L4 INT8/W4 quant (Rust) · L5 kernel opt (0 CPU fallback) · L6 serve + bench + publish.

## License

Code: **Apache-2.0** (see [`LICENSE`](LICENSE)). Chandra 2 **weights** are under Datalab's modified OpenRAIL-M license (free for research/personal and entities under \$2M) and are **not** redistributed here — fetch them from Hugging Face yourself.
