# NemoChonk MLX Port — Implementation Plan

**Status:** ready for implementation, 2026-12-17.
**Implementer:** DeepSeek V4.1 Flash 1214 (bigmac, :30088) via an agent session on bigmac.
**Scope decision (Michael, 2026-12-17):** text + **MTP + vision** in scope. Build a **local mlx-serve plugin first**; upstream it as a PR to ddalcu/mlx-serve afterward — **unless** the Phase-0 audit finds core engine changes are required, in which case we go PR-first instead. Dev box: **bigmac** (M5 Ultra 512 GB). Serving targets: bigmac (dev; Flash later), lilmac (Nano as the QFN-seat candidate).
**Model target:** NemoChonk Nano (Mistral 5 Nano Preview) first; Flash is a later phase on the same plugin (config diffs only).

All facts below verified 2026-12-17 from primary sources. **If you are reading this more than a week later, re-verify the PR states and pack hashes first** — this space moves fast.

---

## 0. Mission and definition of done

Make mlx-serve run NemoChonk Nano natively on Apple Silicon, with MTP and vision, parity-checked against a reference implementation. Done means all of:

1. `LICENSE.md` read and a memo: no blocker for our (personal/research) use.
2. Nano weights downloaded and sha-verified on bigmac.
3. A resharded MLX pack loads in mlx-serve (plugin or fork, per Phase-0 audit).
4. **Text parity:** layer-level parity vs the transformers reference within tolerance (§2, G4), and end-to-end generation sane on a fixed probe set.
5. **MTP:** wired, acceptance + speedup measured at 4K and 256K context, quoted with depth attached.
6. **Vision:** image input works through the full stack; image-prompt parity.
7. **Served on bigmac:** decode t/s, TTFT, and a context ladder (4K / 262K / 512K / 1M) measured; DSA-depth behavior reported honestly (it is the known open question).
8. **Served on lilmac:** Nano running at the expected speed class, plus a verdict memo: does it take QFN's seat (speed + quality vs qwen4 on our tasks)? Michael decides the fleet question from that memo.
9. **Upstream memo:** pure plugin (PR later) vs core changes (PR first), with the evidence that decided it.

---

## 1. Verified facts

### 1.1 The model

NemoChonk Nano = "Mistral 5 Nano Preview", released 2026-12-17 by magnet link + HF, jointly pretrained with NVIDIA (Nemotron Coalition). MoE, 1M context, text+image in / text out, reasoning effort low/high/max (default high).

- 95.2B total / 6.7B active; 72 layers; dim 3072, hidden 12288; 16 heads / **1 KV head**, head_dim 256; vocab 262144 (n4-v6 / tekken, ~262k); untied embeddings; max_position 1048576.
- **Layer pattern** (`hybrid_layer_pattern`): 32 GDP / 8 sparse-MQA / 28 MoE-FFN / 4 dense-FFN. (Flash: 92 layers, 40/12/36/4.)
- Weights: 63.3 GB total — 47.9 GB routed experts (28 MoE layers × 512 experts × 3.34 MB, **MXFP4**), BF16 trunk. Original repo: 4 consolidated safetensors shards (20+20+20+3.3 GB).

### 1.2 Architecture, tensor level

- **GDP = Gated DeltaProduct** (32 layers). Tensors: `decay.A_log`, `decay.dt_bias`, `w_beta`, `w_decay`, `q/k/v_conv1d`, `wo_gate`. **Mistral's vLLM fork runs its fallback prefill as plain GDN with three consecutive delta-rule updates per token — decay on the first, state read on the last.** That is why existing gated-delta kernels host it with no new ops (llama.cpp's PR overview says exactly this). GGUF-side keys (from llama.cpp #35025): `ssm.conv_kernel`, `ssm.state_size` (=qk_head_dim), `ssm.time_step_rank` (=n_v_heads), `ssm.inner_size` (=n_v_heads × v_head_dim), `ssm.decay_min`.
- **DSA sparse attention** (8 layers): `dsa` block in params.json — topk 2048, indexer n_heads 4, head_dim 128, rope_head_dim 0, match_nope true, fp8_indexer true, fp8_kv_cache true, plus a 72-char `sharing` pattern ("full" at fixed positions). Indexer tensors: `weights_proj`, `wk`, `wq_b` (+qscale), `k_norm`, `q_input_norm`. Without DSA support, context caps at indexer_top_k = 2048.
- **KV is tiny**: only 8 attention layers × 1 KV head × 256 → ~1.3 GB at 256K, **~5.4 GB at 1M** (8-bit, indexer keys included; Strata issue #10114 arithmetic). GDP layers carry fixed-size recurrent state (no growth with context).
- **Shortcut MoE** (28 layers): router + routed experts read the residual from **before** the block's mixer; only the shared expert sees the mixer output. Experts are **ungated tanh-clamped squared-ReLU, two matrices** (not SwiGLU), through **768-dim latents** (`expert_latent_dim`, `expert_latent_rms_norm`), MXFP4 fake-quant, 512 routed top-10 + 1 shared; router NORMALIZED_SIGMOID, load-balancing bias in score space, routed_scale 3.16, expert_hidden_dim 4096.
- **MTP block**: one MoE layer, depth 3 (3-token draft), own attention + indexer, **no recurrent layer** (llama.cpp diff comment: "the MTP draft context holds the MTP block alone"). Tensors: `mtp_layers.*` + `mtp_linear` + mtp norms.
- **Residual routing**: `attention_connection` / `ffn_connection` reader/write/retention logits + `wide_residual_readout`. This is hyper-connection machinery — llama.cpp maps them onto existing `HC_ATTN_READ/WRITE/MIX`, `HC_HEAD_READ`, `num_residuals` tensors.
- **Vision**: Pixtral-style — `vision_encoder.ln_pre`, `patch_conv`, 30 transformer layers (attention wq/wk/wo/wv + attention_norm; feed_forward w1/w2/w3 + ffn_norm), `patch_merger.merging_layer`, `vision_language_adapter.w_in/w_out`, `pre_mm_projector_norm`. Special tokens (params.json): image_token_id 10, image_break_token_id 12, image_end_token_id 13. **Le Chonk (Mistral Large 4) also ships a "Pixtral-style vision encoder" and mlx-lm carries `mistral4` — the tower may be a reuse job (Phase-0 probe G5).**
- **Tokenizer/template**: tekken v15 dialect; llama.cpp's template uses `[MODEL_SETTINGS]`, `[THINK]`, tools sections. Original repo ships `tekken.json`.

### 1.3 Serving conventions (from the cards + fork)

- Sampling: **temperature 1.0, top_p 1.0, min_p 0.005**. min_p is NOT a server default — it must go into every request. top_p < 1.0 "increases the chance of endless generations" (fork README; the fork's own reference results were measured at top_p 0.95).
- Reasoning effort set explicitly per request (low/high/max).
- vLLM serve reference: `--tokenizer-mode mistral --config-format mistral --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --max-model-len 1048576`.

### 1.4 License — read this FIRST

**Mistral 5 Ecosystem Open-Weight License** (modified MIT): MaaS operation or organizations above $1B annual revenue need a separate agreement. sysnote's 12-17 read reports the text "narrows internal use" beyond the card summary — **read LICENSE.md (in the original repo) and write a memo before any build work.** Personal/research eval on our fleet: expected fine; anything cogitor/jgb-shaped shipping with it: Michael's call. The vLLM fork's *code* is Apache-2.0; the weights are not.

### 1.5 Reference implementations — maps, not ground

| Source | What it gives you |
|---|---|
| `mistral/Mistral5-NemoChonk-Preview` (vLLM fork, Apache-2.0 code) | Reference implementation; `vllm/models/mistral/mistral_large5` covers BOTH models; GDP-as-plain-GDN fallback; "not max brrrr", TP-only validated, Hopper kernels being tuned |
| `mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF` | transformers-compatible (auto_map → `configuration_nemochonk` / `modeling_nemochonk`) — **our parity oracle**, loads with `trust_remote_code=True` |
| llama.cpp PR #35028 (ngxson, draft) + #35025 (eauchs, stacked) | Published tensor→role map (`MODEL_TENSOR.*`), ssm keys, HC mapping, lightning-indexer wiring; text-only, ctx capped 2048 (dense ≡ sparse at that depth), CPU+Metal tested vs PyTorch reference; DSA/MTP/vision "can follow separately" |
| basalt PR #3018 (draft) | 72-sublayer parity vs Mistral's reference (max abs dev 6.841e-6) — the parity bar to aim at; parity binaries per component |
| Strata issue #10114 | Most detailed public architecture read: KV arithmetic, shortcut-MoE structure, GDP fallback detail; notes Mistral Small 4 was closed out-of-scope there (#4694) |

### 1.6 mlx-serve inventory (NOT kernel-audited — Phase 0 prices it)

- Served types include: `qwen3_next` (DeltaNet), `qwen3_5`/`qwen3_5_moe` (GatedDeltaNet + MoE/dense, shared-expert routing), `qwen4`/`qwen4_moe`/`qwen4_exp` (Qwen4 family: GDN+QSA, hyper-connections, n-gram PLE), `glm5_next`, `nemotron_h` (hybrid + MTP head), `deepseek_v4`/`v41`, `bailing_hybrid`.
- MTP machinery exists: qwen4-mtp pack pattern; nemotron_h bare-key `mtp_head.safetensors` pattern.
- Plugin system: `docs/plugin-model.md` — "write a plugin without rebuilding the server"; served types live in a plugin table (`served.zig`). 22 community plugins exist at kit 26.12.3.
- GGUF fallback: embedded llama.cpp serves any GGUF first-class (the mrfakename ladder exists: MXFP4_MOE/Q3_K_M/Q4_K_M/Q6_K/Q8_0) — the fallback lane if the PRs merge, but NOT this project's goal.
- **No mlx-serve source checkout exists on either box yet** — clone `ddalcu/mlx-serve` on bigmac in Phase 0.

### 1.7 Fleet and budget

- **bigmac** (M5 Ultra 512 GB): dev box. DeepSeek-1214 quality arm on :30088 (the implementer). Nano (~63.3 GB + KV) fits easily; Flash (~258 GB) fits for the later phase. **Co-residency: budget DeepSeek arm + pack + KV before loading both** — unified memory, every Metal client pays other processes' wired pools. Write the budget down before Phase 5.
- **lilmac** (M5 Max 128 GB, 614 GB/s): Nano serving target — ~63.3 GB weights + ~5.4 GB KV@1M ≈ 70 of 128 GB. qwen4 daily (:30089, 143–145 t/s measured); QFN on the shelf.
- Speed class (estimate, measure don't assume): Nano ≈ 3.7 GB/token active at MXFP4 → **~40–70 t/s on lilmac-class silicon** (QFN anchor: ~46–68 measured at 3.2 GB/token); M5 Ultra higher. Decode t/s ≤ bandwidth ÷ bytes-read-per-token; the divisor is active bytes, never file size.

---

## 2. Phase 0 — gates (half a day). Do not skip; each produces a memo.

- **G1 License:** read LICENSE.md; memo: blocker or not for our use.
- **G2 Weights:** `hf download mistralai/NemoChonk-Nano-95B-A7B-Preview` on bigmac (63.3 GB); record sha256 of every shard. Also fetch the `-HF` repo (oracle) and note the original repo's `tekken.json` + `params.json`.
- **G3 Plugin-expressiveness audit (the decision gate):** clone `ddalcu/mlx-serve` (tag ≥ 26.12.2); read `docs/plugin-model.md` + the qwen4/qwen3_5/qwen4_exp plugin sources; for EACH component — (a) GDP-on-existing-GDN, (b) DSA indexer vs QSA, (c) HC read/write/retention vs qwen4_exp's hyper-connections, (d) shortcut-MoE latent + relu² experts, (e) MTP block, (f) ViT tower — answer: pure plugin, or core change needed? **Memo: PURE PLUGIN vs CORE CHANGES.** If core changes are required, STOP and report to Michael — his condition: upstream-worthiness then changes the build order (PR-first).
- **G4 Parity oracle:** install transformers; load the `-HF` repo with `trust_remote_code=True` on bigmac (CPU or MPS is fine — it's the reference, not the racer). Fix a probe set: ~8 short prompts (fixed seeds, greedy where possible) + 1 long-context slice; record reference top-k logits + KLD baselines. **Positive control: reference-vs-must-match-itself.**
- **G5 Vision reuse probe:** does mlx-lm's `mistral4.py` (or the mlx-serve gemma4/qwen4_exp vision paths) carry a Pixtral-style tower we can reuse? Memo.
- **G6 Re-verify:** re-check llama.cpp #35028/#35025 state (draft as of 12-17) and basalt #3018 — they may have merged or moved; the maps age.

## 3. Phase 1 — pack reshard (hours, do it early so the engine has something to load)

1. **First probe:** MXFP4 group layout in the safetensors (group 32? e8m0 shared scales? tensor naming) vs MLX's native mxfp4 format. If compatible: reshard keeps the shipped packing — routed experts stay MXFP4 (47.9 GB), trunk stays BF16. If not: dequant→requant to MLX mxfp4. **No calibration route exists or is needed** — MXFP4 is the shipped precision; there is no higher-precision source.
2. Reshard the FULL tensor set (trunk + GDP + DSA + MoE + dense + embeddings + MTP + vision) — MTP/vision tensors are inert until Phases 3–4.
3. Pack layout per our conventions (cf. `Qwen4-35B-A3B-oQ4e-mtp`): name it `NemoChonk-Nano-95B-A7B-mxfp4-mtp`, sha-verify, record.
4. Gate: pack loads in a bare MLX session; tensor shapes match params.json.

## 4. Phase 2 — text path (1–3 days)

Component order (each with its own parity gate before moving on):

1. Embeddings + norms + dense FFN layers (relu², tanh-clamped — get the activation exactly right).
2. GDP layers → existing GDN path (map tensors via the llama.cpp `MODEL_TENSOR` table; three-consecutive-delta-update semantics; decay_min clamp).
3. Shortcut MoE (pre-mixer residual read for router+routed; shared expert post-mixer; 768-dim latents; MXFP4 expert dequant path).
4. DSA sparse layers (indexer: weights_proj/wk/wq_b/k_norm/q_input_norm; top-2048 selection; fp8 indexer + fp8 KV; sharing pattern).
5. HC residual routing (read/write/retention logits; wide_residual_readout).
6. Tokenizer (tekken v15) + chat template (`[MODEL_SETTINGS]`/`[THINK]`/tools) + reasoning-effort dial + sampling defaults (temp 1.0/top_p 1.0/min_p 0.005).

**Parity gates (per component and end-to-end):** layer-level parity vs the transformers oracle — basalt's bar: all sublayers, max abs deviation < 1e-4 on tiny slices; then real-slice KLD (Ergo pattern: ~1e-5 tiny / ~1e-4 real). Set `MLX_ENABLE_TF32=0` before importing mlx for every parity run. **Prove each probe can fail** (sabotage one weight; watch the probe redden) before trusting a green.

**KV:** 8-bit KV first (int4 fails past ~40K in our own study; int8 is near-lossless). Record KV bytes/token measured.

## 5. Phase 3 — MTP (0.5–1 day)

- Wire the MTP block (1 MoE layer, depth 3, attention+indexer, no recurrent) into mlx-serve's MTP machinery (qwen4-mtp pattern); draft rollback.
- Measure: acceptance at engine defaults + an n_max ladder; **quote every gain with its context depth attached** (our MTP law — gains die with depth on this architecture family); beware the short-probe warm-up trap (short probes price per-load compile, not steady-state).
- Expectations: siblings run 58–66% acceptance; ours is unmeasured until you say so.

## 6. Phase 4 — vision (1–2 days)

- If G5 found reusable tower code: port it. Else implement: ViT (30 layers: patch_conv → ln_pre → attention wq/wk/wo/wv + norm → FFN w1/w2/w3) + patch_merger + vision_language_adapter; image tokens 10/12/13; template handling for image parts.
- Gate: image input end-to-end; image-prompt parity vs oracle (same tolerance as text).

## 7. Phase 5 — serve + measure (0.5–1 day)

- Serve on bigmac via mlx-serve. Report: decode t/s (with silicon attached), TTFT, MTP acceptance/speedup at 4K and 256K.
- **Context ladder: 4K / 262K / 512K / 1M** — measure KV bytes + decode rate at each rung. DSA-at-depth is the known open question (llama.cpp's own checklist: "DSA long context (need investigation)"); if it degrades, report the inflection, don't hide it.
- Tool calls + reasoning-effort dial through mlx-serve's parsers (mistral reasoning/tool-call parsers exist in the vLLM fork as reference).
- Write the bigmac co-residency budget BEFORE loading DeepSeek + Nano together.
- Then lilmac: serve Nano; the **QFN-seat verdict memo** — speed class vs the ~40–70 t/s estimate, and quality vs qwen4 on our oneshot tasks (the index gap must survive our tasks; QFN→qwen4 was flat there despite a 3.5-point AA gap). Michael decides the fleet question.

## 8. Phase 6 — upstream + Flash (later)

- Upstream memo per G3's outcome: pure plugin → submit plugin PR to ddalcu/mlx-serve (community-plugin precedent exists); core changes → fork-first PR. Michael's call either way.
- Flash (bigmac only, ~258 GB): same plugin, config diffs — 92 layers (40 GDP/12 sparse/36 MoE/4 dense), BF16 trunk, GDP decay lower bound, router bias on logits, no shortcut flag on MTP MoE. One `mistral_large5`-equivalent code path should cover it.

## 9. Risks and unknowns (honest list)

1. **DSA-vs-QSA algebra details** (fp8 indexer, match_nope, sharing pattern, decay_min clamp) — the most likely place "kernel exists" turns into "new kernel needed" (the weeks-risk). G3 prices it.
2. **HC coverage** of NemoChonk's read/write/retention formulation vs qwen4_exp's hyper-connections — unaudited.
3. **DSA long context at depth** — unproven in ANY engine; expect the 1M rung to be the hard one.
4. **MTP acceptance** — unknown until measured.
5. **The whole "days not weeks" estimate assumes mlx-serve's GDN/QSA/HC paths take a new model_type cleanly** — nobody has audited the kernel internals; G3 exists precisely to price this before commitment.
6. **License** — read first; sysnote flagged narrowing language.
7. Everything here is 12-17 vintage; PRs merge, packs move. Re-verify (G6).

## 10. Pitfall bank (wiki laws this project must obey)

- Parity runs: `MLX_ENABLE_TF32=0` before importing mlx (TF32 default flips ~8e-4 rel error).
- Every probe gets a positive control; prove it can fail (sabotage) before trusting green.
- Read artifacts back from disk; a bundle that answers may not have loaded its data.
- Speed claims carry silicon + depth; MoE divisor = active bytes/token (~3.7 GB here), never file size.
- KV: 8-bit first; int4 is the risky arm past ~40K.
- Sampling: min_p 0.005 in EVERY request; top_p 1.0 (lower risks endless generation).
- Benchmarks: sub-1-point gaps are noise; requirement changes move scores — our own tasks are the arbiter, not the index.
- Memory: unified pool — budget co-residency before loading two arms; RSS lies, `footprint -p` is the oracle.

## 11. Handoff mechanics

- This file: `~/localllm/NEMOCHONK-PLUGIN-PLAN.md` (localllm repo — `git pull` on bigmac).
- Session on bigmac: agent CLI pointed at the local DeepSeek-1214 arm (:30088), this file as first context.
- Wiki reading (bigmac has the clone): `entities/nemochonk.md` (all model facts + sources), `concepts/mlx-model-port.md` (port taxonomy), `concepts/mtp-speculative-decoding.md` (MTP laws), `concepts/decode-bandwidth-math.md` (speed math), `concepts/why-local-llm-feels-dumber.md` (KV/quant interactions), `concepts/vacuous-green.md` (probe discipline).
- Report cadence: one memo per phase gate (G1–G6, then each phase). Blockers logged, not sat on.