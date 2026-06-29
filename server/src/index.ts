// chandra-npu server — OpenAI-compatible OCR endpoint.
//
// Thin TypeScript layer over the Rust runtime (via napi-rs, wired in L6).
// For now it only exposes a health endpoint so the surface is testable early.
// See spec/SPEC_STUDY_CHANDRA_NPU.md §3 (serve) and §1 (OpenAI-compat contract).

import { createServer } from "node:http";

const PORT = Number(process.env.PORT ?? 8092);

const server = createServer((req, res) => {
  if (req.url === "/health") {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ status: "ok", model: "chandra-ocr-2", runtime: "xdna2-npu", ready: false }));
    return;
  }
  // /v1/chat/completions (image-in) and /ocr land in L6, backed by the Rust runtime.
  res.writeHead(501, { "content-type": "application/json" });
  res.end(JSON.stringify({ error: "not_implemented", detail: "runtime lands in L6" }));
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`chandra-npu server (stub) on http://127.0.0.1:${PORT} — see /health`);
});
