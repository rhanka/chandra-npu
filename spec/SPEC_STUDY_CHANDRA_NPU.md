# SPEC_STUDY — `chandra-npu` : Chandra 2 OCR full-NPU sur XDNA 2 (Strix Halo)

**Date :** 2026-06-29
**Statut :** design validé (sections §1–§6), exécution itérative en cours
**Repo cible :** `github.com/rhanka/chandra-npu` (public)
**Machine :** AMD Ryzen AI Max+ 395 « Strix Halo » — NPU XDNA 2 (`/dev/accel0`) + iGPU Radeon 8060S (`gfx1151`) + 128 GB mémoire unifiée

---

## 0. Motivation

Les factures OCR via l'API Mistral OCR coûtent cher à l'échelle. Objectif : un OCR **local, ~0 €/page**, sur le matériel déjà possédé, en exploitant le **NPU XDNA 2** (inutilisé aujourd'hui pour le VLM-OCR — c'est le trou de l'écosystème que ce projet comble).

Modèle cible décidé : **Chandra OCR 2** (`datalab-to/chandra-ocr-2`), meilleur open-weights sur le seul benchmark **français** indépendant connu.

---

## 1. But, non-buts, livrable

**But.** Une **librairie publiable** (`chandra-npu`) qui exécute Chandra 2 *de bout en bout sur le NPU XDNA 2* — encodeur vision **et** décodeur Qwen 3.5 — et expose l'OCR (image/PDF → markdown/JSON avec layout) via une API **OpenAI-compatible**.

**Non-buts (approche B — « full-NPU puriste »).**
- ❌ Aucun chemin iGPU/ROCm dans le runtime livré. L'iGPU/CPU = **oracle de validation** en dev seulement.
- ❌ Aucun fallback CPU silencieux en prod : tout op qui retombe sur CPU est soit kernelisé (C++/AIE), soit documenté comme limite mesurée.
- ❌ **Aucun Python** nulle part (ni runtime, ni build, ni oracle de dev).
- ❌ **Aucun ONNX** (la voie ONNX naît d'un `torch.onnx.export` Python → écartée).
- ❌ Pas de multi-modèles : un seul modèle, Chandra 2.

**Livrable.** Paquet autonome publié sur `github.com/rhanka/chandra-npu`, installable, serveur OpenAI-compat (branchable sur le provider `local` de `kog`), pipeline d'artefacts reproductible, note de licence.

---

## 2. Décisions actées (log)

| # | Décision | Raison |
|---|---|---|
| D1 | Approche **B full-NPU puriste** (pas A hybride, pas C iGPU) | objectif = publier la lib NPU, pas juste « OCR qui marche » |
| D2 | Modèle = **Chandra 2** (~5,3 B BF16, base Qwen3.5-VL) | meilleur open-weights FR (bench indép. arXiv 2602.11960) |
| D3 | Langages = **TypeScript + Rust uniquement** | maintenabilité, packaging propre, pas de runtime Python |
| D4 | **Éliminer Python** y compris l'oracle de dev | choix utilisateur ; force la voie native (cf. D6) |
| D5 | **C++/MLIR-AIE** accepté, isolé aux kernels XDNA 2 | seul moyen physique d'atteindre 0 fallback CPU |
| D6 | Voie runtime = **kernels natifs style FastFlowLM**, PAS ONNX/Vitis AI EP | D4 tue la voie ONNX ; FLM = ce que `kog` utilise déjà |
| D7 | Oracle numérique = **`candle`** (Rust, CPU) | référence sans Python pour les gates d'équivalence |
| D8 | Pont Rust↔TS = **napi-rs** | addon natif standard Node |
| D9 | Repo dédié public `rhanka/chandra-npu`, commits itératifs sur `main` | publication itérative demandée |
| D10 | `kog` est **miné pour ses méthodes**, pas étendu | Spike A (export/RoPE), quant INT8 streaming, run-npu/FLM, memlock |

---

## 3. Architecture (modules isolés, une responsabilité chacun)

| Module (dossier) | Responsabilité | Langage | Réutilise de `kog` |
|---|---|---|---|
| `crates/chandra-core` | host runtime : session NPU, KV-cache, boucle décode autoregressive, FFI kernels + XRT | **Rust** | run-npu, memlock/CAP_IPC_LOCK |
| `crates/chandra-core` (sous-mod) | chargement poids `safetensors`, quant INT8/W4 (calcul scales + arrondi), préprocess image, tokenizer | **Rust** (`safetensors`, `image`, `tokenizers`) | quant INT8 streaming (méthode) |
| `crates/chandra-oracle` | forward de référence Chandra 2 (vision + décodeur) sur CPU pour les gates | **Rust** (`candle`) | gate D5 (méthode) |
| `kernels/` | kernels XDNA 2 : ViT (patch-embed, attention image) + décodeur Qwen3.5 | **C++/MLIR-AIE** | libs `*_npu.so` (modèle) |
| `server/` | API OpenAI-compat (`/v1/chat/completions` image-in, ou `/ocr`), 1 port | **TypeScript** (Node) | sidecar (forme) |
| pont | Rust↔TS | **napi-rs** | — |
| `bench/` | précision (factures réelles + sous-ensemble FR), débit (pages/s, tok/s), **rapport couverture NPU vs CPU** | **TS** (vitest) + harnais Rust | — |

**Stratégie runtime (épine dorsale).** On suit la voie **FastFlowLM** (kernels XDNA 2 natifs + chargement direct des poids), pas la voie ONNX+Vitis AI EP (écartée par D4). Le label « full-NPU » est atteint quand **0 op ne retombe sur CPU**.

---

## 4. Flux de données

```
PDF/image → rendu tuiles → préprocess (resize/normalize/patchify)   [Rust]
   → [NPU] encodeur vision (kernels AIE) → vision tokens
   → projector → [NPU] décodeur prefill → [NPU] décode autoregressif (KV-cache)
   → détokenize → markdown / JSON + layout                          [Rust]
   → exposition OpenAI-compat                                       [TS]
```

---

## 5. Lots, ordonnés par le risque

| Lot | Contenu | Gate de sortie | Dépendances dures |
|---|---|---|---|
| **L0** | Oracle `candle` : forward Chandra 2 (vision + décodeur) sur CPU | features & logits ≈ sorties publiées/API (tol. à fixer) | Rust toolchain, poids HF |
| **L1** ⚠️ | Kernels **vision tower** XDNA 2 (*make-or-break*) | parité features vs oracle (max abs diff, seuil) | **toolchain MLIR-AIE/Peano**, XRT |
| **L2** | Kernels **décodeur Qwen3.5** + KV-cache XDNA 2 | parité logits vs oracle | idem L1 |
| **L3** | Bout-en-bout sur NPU | top-1 match + diff bornée vs oracle (gate type D5 kog) | L1+L2 |
| **L4** | Quant **INT8/W4 en Rust** des 2 blocs | précision sur **factures réelles** ≥ seuil | L3 |
| **L5** | Optimisation kernels (perf, **0 fallback CPU**) + débit | rapport couverture = 100 % NPU ; pages/s mesuré | L4 |
| **L6** | Serve TS + bench + **publication** | endpoint OpenAI-compat vert ; README/licence | L5 |

**État toolchain (2026-06-29) :** Rust absent (rustup à poser) ; AIE absente (verrou L1+) ; NPU `/dev/accel0` présent ; FLM `/opt/fastflowlm` présent ; iGPU `gfx1151` présent.

---

## 6. Gestion d'erreurs & risques

- **R1 (dominant) — kernels AIE ViT inexistants/durs.** Précédent public quasi nul pour l'attention image sur AIE. *Mitigation :* L0 (oracle) donne la spec exécutable ; L1 attaqué en premier ; double-revue + codex sur chaque design de kernel.
- **R2 — toolchain MLIR-AIE non installée / licence AMD.** Bloque L1+. *Mitigation :* remontée explicite à l'utilisateur ; tout le travail non-kernel (L0, scaffold, weights, tokenizer, serveur) avancé en parallèle.
- **R3 — binding/perf candle pour Qwen3.5-VL.** candle CPU peut être lent ; OK car oracle = correction, pas perf.
- **R4 — dérive numérique post-quant.** Gate précision factures bloquant ; repli W8 si W4 dégrade trop.
- **R5 — réseau sandbox (crates.io 403 observé).** Vérifier `cargo fetch` ; sinon miroir/vendoring.
- **R6 — précision factures (formulaires).** Chandra v1 faible sur *forms* (0,375 vs Gemini 3 0,725). À mesurer sur factures réelles (L4) ; v2 attendu meilleur.

---

## 7. Tests (pyramide, style `kog`)

1. **Équivalence numérique** kernels NPU vs oracle candle (par bloc puis e2e) — gate bloquant.
2. **Précision** sur held-out de **factures réelles** + sous-ensemble FR (métrique type CER / olmOCR).
3. **Débit** : bench pages/s + tok/s, non-régression.
4. **Couverture NPU** : % ops NPU vs CPU, suivi lot par lot jusqu'à 100 %.

---

## 8. Licence & publication

- Code `chandra-npu` : **Apache-2.0** (comme `kog`).
- Poids Chandra 2 : **OpenRAIL-M modifiée** (libre recherche/perso/société < 2 M$ ; interdit de concurrencer l'API Datalab). Non redistribués — tirés depuis HF par l'utilisateur.

---

## 9. Faits de recherche (sources, ~juin 2026)

- Chandra 2 = `datalab-to/chandra-ocr-2`, base **Qwen3.5-VL**, ~5,3 B BF16 (~10,6 GB), « 4B » marketing, sorti 03/2026. *(HF, Datalab blog)*
- Meilleur open-weights sur bench **FR** indépendant **arXiv 2602.11960** : 0,664 vs Mistral OCR 0,459. Faible sur *forms* (0,375). *(arXiv)*
- olmOCR-bench : Chandra 2 85,8 ≈ Mistral OCR 4 85,2 (auto-déclarés). *(HF, mistral.ai)*
- OmniDocBench : GLM-OCR 0,9B 94,62 / PaddleOCR-VL 94,50 devant tous. *(arXiv 2603.10910)*
- NPU XDNA2 : FastFlowLM/Lemonade = décodeurs **texte** uniquement ; aucun VLM/encodeur vision sur NPU à ce jour. *(FastFlowLM GitHub, llm-tracker)*
- Strix Halo : runtime local documenté = iGPU `gfx1151` ; NPU « zone de recherche, zéro benchmark inférence ». *(llm-tracker, phoronix)*

---

## 10. Journal d'itérations (loop, publié sur `main`)

- **It. 1 (2026-06-29)** — init repo, spec, scaffold, double-revue, premier push public.
- **It. 2 (2026-06-29)** — revue adversariale Claude : **prémisse invalidée** (cf. §11), vérifiée sur `/opt/fastflowlm`. Direction en revalidation (décision Track A/B).

---

## 11. ADDENDUM (2026-06-29) — Correction de prémisse (revue adversariale + vérif sol)

⚠️ **La prémisse centrale (§0, §9, D6, R1) est FAUSSE.** Vérification directe sur l'install live `/opt/fastflowlm` :

FastFlowLM exécute **déjà** un encodeur vision **Qwen3.5-VL sur ce NPU XDNA 2**, pour la famille d'architecture exacte de Chandra 2 :
- `libqwen3_5vl_npu.so` (live, 2,4 MB) : symboles `Qwen3_5VLImageEncoder::{encode, init_weights(SafeTensors&)}`, `gen_mha_vision_attention(...Qwen3_5VLImageEncoder*)`, `conv3d_patch_embed` (+ `_avx512*`), `apply_rotary_pos_emb_vision_inplace`.
- xclbins : `Qwen3.5-4B-NPU2/{vision_mm, vision_attn, GateDeltaNet_prefill}.xclbin` (+ `Qwen3-VL-4B`, `Qwen2.5-VL-3B` avec `vision_window_attention`).
- `model_list.json` : famille `qwen3.5`, `"vlm": true`, variants 0.8B/2B/4B, poids `vision_weight.q4nx`.

**Conséquences vérifiées :**
1. Le travail kernel « make-or-break » (L1) **existe déjà** — mais en **binaire fermé** (xclbins + `.so`, pas de source).
2. Le décodeur Qwen3.5 est un **hybride GatedDeltaNet/SSM** (symboles `linear_attn`, `ssm_*`, `GateDeltaNet_prefill.xclbin`) — plus dur qu'un décodeur transformer standard (L2 sous-estimé).
3. **« 100 % NPU / 0 fallback CPU » (gate L5) est irréaliste** : la référence FLM garde `conv3d_patch_embed` et la RoPE vision **sur CPU/AVX-512**. → remplacer par une **cible de couverture mesurée**.
4. **Contradiction de licence** : impossible de publier en Apache-2.0 une lib embarquant les `.so`/xclbins fermés de FLM (licence FLM à vérifier).
5. **Oracle candle = piège multi-mois + circularité** : candle ne couvre ni Qwen3.5-VL ni GatedDeltaNet ; l'API ne fournit pas d'activations par-tenseur → gate L0 non vérifiable en l'état. *Mitigation proposée :* assouplir D4 en « pas de Python dans l'artefact livré » pour autoriser **une** capture de fixtures dorées (quarantaine, reproductible) depuis HF transformers.

**Re-séquencement recommandé (spikes les moins chers d'abord) :**
- **S0 (≈1 j)** : `flm run` un Qwen3.x-VL sur une image → prouve la vision-sur-NPU aujourd'hui + donne une référence gratuite.
- **S1 (≈1-2 j)** : spike toolchain MLIR-AIE (build 1 GEMM, run via XRT sur `/dev/accel0`).
- **S2 (≈2-3 j)** : porter les poids fine-tunés Chandra 2 → `q4nx` via `Qwen3_5VLImageEncoder::init_weights(SafeTensors&)`.

**→ Décision projet requise (Track A vs B) — voir conversation.** Codex GPT-5.5 (xhigh) encore en cours, sera intégré dès réception.
