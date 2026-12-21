# r/LocalLLaMA scout (round 81) — for inferdna2

**Scope / method.** Read-only. Direct Reddit returns 403; material is from Internet Archive snapshots + thread captures. Three listing snapshots in `tools/ref/`:
- `r81_reddit_wayback0.html` — capture 2026-12-01 09:45:17 UTC
- `r81_reddit_wayback.html` — capture 2026-12-05 00:55:32 UTC
- `r81_reddit_wayback2.html` — capture 2026-12-07 00:48:52 UTC

Each listing is Reddit's SSR "best" feed: only **3 organic posts**. Dec 5/Dec 7 feed slot 1 is a promoted Apple ad (`u/apple`), ignored. **8 unique organic posts total.** Five threads were fetched via Wayback; each archived thread rendered **25 comments** (top of tree, not all). `r81_reddit_posts.txt` holds only the Dec 5 snapshot's 3 posts; this file supersedes it.

## 1. Feed posts visible in the three snapshots

### Dec 1 2026 09:45 UTC — `r81_reddit_wayback0.html`
| # | Title | Score | Cmts | Type / domain | Permalink | Embedded links / notes |
|---|---|---|---|---|---|---|
| 1 | Someone used AI to rewrite Nvidia's Linux driver in Rust, and its unlocked clocks already beat the original | 1086 | 206 | link / xda-developers.com | https://www.reddit.com/r/LocalLLaMA/comments/1y9pnfw/someone_used_ai_to_rewrite_nvidias_linux_driver/ | https://www.xda-developers.com/nvidia-linux-driver-rewritten-in-rust-ai/ ; off-topic |
| 2 | Official Statement: Qwen Models Will Stick to Open Source to the End! | 5402 | 591 | image / i.redd.it | https://www.reddit.com/r/LocalLLaMA/comments/1xm28e6/official_statement_qwen_models_will_stick_to_open/ | image https://i.redd.it/cjcpaqzw98zh1.jpeg ; thread fetched (Nov 5: 4910/545) |
| 3 | Qwen4-4B, 27B and 35B-A3B spotted across multiple inference engines. A compilation of everything we know so far. | 715 | 247 | multi_media / self.LocalLLaMA | https://www.reddit.com/r/LocalLLaMA/comments/1y9fk0i/qwen44b_27b_and_35ba3b_spotted_across_multiple/ | **selftext embedded (2.2 KB)**, 6 GitHub links; thread fetched (Dec 6: 875/320) |

### Dec 5 2026 00:55 UTC — `r81_reddit_wayback.html`
| # | Title | Score | Cmts | Type / domain | Permalink | Embedded links / notes |
|---|---|---|---|---|---|---|
| 1 | Qwen 4 35B A3B is the first model (at this scale) that feels like a frontier model. | 886 | 393 | text / self.LocalLLaMA | https://www.reddit.com/r/LocalLLaMA/comments/1ycr0wi/qwen_4_35b_a3b_is_the_first_model_at_this_scale/ | **selftext embedded (446 chars)**; thread fetched (Dec 6: 1532/596) |
| 2 | Stories coming out about Jensen | 3711 | 645 | image / i.redd.it | https://www.reddit.com/r/LocalLLaMA/comments/1xuvexw/stories_coming_out_about_jensen/ | image https://i.redd.it/65on3u19ea1i1.png ; off-topic |
| 3 | Looped Qwen4-35b uncensored(overthinking reduced) | 146 | 28 | link / huggingface.co | https://www.reddit.com/r/LocalLLaMA/comments/1yczz8a/looped_qwen435b_uncensoredoverthinking_reduced/ | https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Strata/tree/main ; thread not fetched (IA 503/timeout) |

### Dec 7 2026 00:48 UTC — `r81_reddit_wayback2.html`
| # | Title | Score | Cmts | Type / domain | Permalink | Embedded links / notes |
|---|---|---|---|---|---|---|
| 1 | Which Qwen4-35B-A3B should you run? I tested BF16, FP8, Strata and a Unsloth GGUF on the same benchmarks | 408 | 100 | video / v.redd.it | https://www.reddit.com/r/LocalLLaMA/comments/1yedmpg/which_qwen435ba3b_should_you_run_i_tested_bf16/ | video https://v.redd.it/41esnpt9iy5i1 ; no selftext in listing; thread fetched (Dec 6 19:51: 200/59), selftext 4.8 KB |
| 2 | Stories coming out about Jensen | 3725 | 646 | image / i.redd.it | https://www.reddit.com/r/LocalLLaMA/comments/1xuvexw/stories_coming_out_about_jensen/ | repeat |
| 3 | [Release] Qwen4 35B A3B GSQ-RCO | 930 | 198 | gallery / reddit.com | https://www.reddit.com/r/LocalLLaMA/comments/1ye58hn/release_qwen4_35b_a3b_gsqrco/ | 2 gallery images; no selftext in listing; thread fetched (Dec 6 19:01: 811/167), selftext 4.3 KB |

Sidebar / community highlights (not feed posts, no scores shown): Dec 1: Best Audio Models - Nov 2026 Megathread (`1xxpxvi`), [Bi-Weekly Megathread] Project Showcase (`1y59hlv`); bookmarks on all: Best LLMs Megathread (`1vkmhyl`), Best VLMs Megathread (`1vx7ei1`), Best Audio Models (`1xxpxvi`).

## 2. Topic findings (evidence-backed)

### 2.1 Qwen4-35B-A3B architecture + GSQ-RCO quant (1ye58hn, 1y9fk0i)
- Architecture (1ye58hn selftext): 40 layers = 30 Gated DeltaNet linear attention + 10 Qwen Sparse Attention; 256 routed experts + 1 shared, 8 active/token; 35B total / 3B active; **20B-parameter n-gram embedding**; 1M context; BF16 base.
- 1y9fk0i selftext: same `Qwen4ExpForConditionalGeneration` as 3.8 Flash-Next, 256 experts vs 512 and 8 active vs 10 ("mini flash-next"); also hidden 2048, hyperconnections, PLE ngram, native MTP; `qwen4-omni-120b-think`, `qwen4-plus`, `qwen4-coder-plus`, `qwen4.5-max` referenced in PRs/test suites (unconfirmed). Links: openvino PR 40118, rkazants/openvino commit c6574311, sgl-amd-mono PR 227, ROCm/aiter PR 8940, llama.cpp issue 31072, qwen-code PR 15762.
- **Four GGUFs** (1ye58hn): IQ2_S 2.75 bpw **13.39 GB**; Q2_K_XL 3.00 bpw **14.46 GB**; IQ3_XXS 3.25 bpw **15.54 GB**; IQ3_S 3.50 bpw **16.61 GB**. bpw averages exclude token embedding, n-gram table and MTP.
- **Memory split**: token embedding BF16 1.02 GB per file is a lookup table kept in **system RAM, no VRAM**; **11.88–15.11 GB** of each file goes to the GPU. n-gram table (20.5B params) ships once: **BF16 40.96 GB** or **Q8_0 21.76 GB**, a lookup table in system RAM; type changes "neither VRAM nor speed". MTP layer is **Q4_K, 0.49 GB**, loaded only when enabled. (File total minus GPU portion is ~1.5 GB ≈ 1.02 GB token embedding + 0.49 GB MTP; the MTP layer's placement when enabled is not stated.)
- **Quant method**: GSQ = Gumbel-Softmax Quantization (learned grid assignments + group scales, standard GGUF types); RCO = Riemannian Constrained Optimization (191 tensors, 161 choices; attention+head ladder IQ4_XS–Q8_0; routed experts **Q1_0–IQ3_S**).
- **Results** (xhigh; AIME25 10 runs, GPQA-Diamond & LiveCodeBench v6 3 runs):
  | Model | bpw | On GPU | AIME25 | GPQA-D | LCB v6 | Avg | Share of base |
  |---|---|---|---|---|---|---|---|
  | Base | 16 | 69.06 GB | 95.33 | 88.72 | 70.86 | 84.97 | 100.0% |
  | IQ2_S | 2.75 | 11.88 GB | 92.33 | 86.03 | 68.38 | 82.25 | 96.8% |
  | Q2_K_XL | 3.00 | 12.96 GB | 92.67 | 87.54 | 68.95 | 83.05 | 97.7% |
  | IQ3_XXS | 3.25 | 14.03 GB | 95.00 | 87.54 | 71.24 | 84.59 | **99.6%** |
  | IQ3_S | 3.50 | 15.11 GB | 94.33 | 86.20 | 72.19 | 84.24 | **99.1%** |
  "IQ3_XXS keeps 99.6% ... IQ3_S 99.1%; difference is noise; if IQ3_S fits, use it."
- **Running**: standard GGUF; llama.cpp with Qwen4 support (`ggml-org/llama.cpp#33626`); second file is the n-gram table, link it as `...-00002-of-00002.gguf` or use `--ple engram.gguf`; `llama-server -m ... -ngl 99 --reasoning-effort xhigh`; add `--spec-type draft-mtp --spec-draft-n-max 3`. Links: HF `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, `github.com/IST-DASLab/GSQ-RCO-eval`, arxiv 2604.18556 (GSQ), 2605.00649 (RCO), `github.com/IST-DASLab/GSQ`, `github.com/IST-DASLab/RCO`.
- **Cross-check with our repo**: `docs/ENGINE_FLOW.md` §4 reports `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` at 35,560 MiB total and PLE `[128,160003584]` Q8_0 **20,752 MiB**. Reddit: 15.54 GB IQ3_XXS + 21.76 GB Q8_0 n-gram = 37.30 GB ≈ 35,560 MiB; 21.76 GB ≈ 20,752 MiB. Confirms shard2 = n-gram/PLE table and our accounting matches the publisher. Our round-50 histogram (incl. BF16:78, IQ1_M:2, IQ2_XXS:11, IQ2_XS:9, IQ3_S:66) vs RCO's stated expert ladder Q1_0–IQ3_S: check whether Q1_0 is needed for the other builds if we target IQ2_S/Q2_K_XL.
- **Comments (1ye58hn, top 25 of 167)**: IQ3_XXS often equal/better than IQ3_S on benches (maternion, 95 pts); "It's noise" (crusaderky); Qwen4 is noisy even at high precision, likely because only 3B active (riding_the_flow); Q3.8 FN on IQ3_XXS for 2 months showed no difference vs IQ3_S (SomeoneInHisHouse); on Qwen3.6 35B + finetunes, IQ3_XXS sometimes beat Q4 with >2x speed (maximo101); no head-to-head vs Unsloth IQ4_XS in rendered comments; benchmark-overfit/CI criticism (Holiday_Point_603, Melodic-Clue9555, Dabalam). n-gram file-naming instructions + `--ple engram.gguf` (maximo101/maternion); "biggest engram table tradeoffs?" left unanswered in rendered comments.

### 2.2 Four-way quant/engine comparison (1yedmpg)
Hardware: Ryzen 9 9950X, RTX PRO 6000 Blackwell 96 GB, 400 W cap; one model at a time, one request; thinking on; **MTP drafting with 2 draft tokens on all four**.
| | BF16 | FP8 | Strata Balanced | Unsloth UD-IQ4_XS |
|---|---|---|---|---|
| Engine | vLLM day-0 | same vLLM | Strata 0.2.27 | llama.cpp b12977 |
| On disk / context / n-gram | 113.7 GB / 1M / SSD | 60.2 GB / 1M / GPU | 44.8 GB / 512K / RAM | 32.0 GB / 1M / SSD |
| BFCL (900) | 66.0% | 66.8% | 67.0% | 65.2% |
| Needles, 3 fill levels | 130/135 | 133/135 | 132/135 | 129/135 |
| Needles at largest prompt | 42/45 @1.04M | 44/45 @1.04M | 45/45 @519K | 42/45 @1.04M |
| Wait for first token at that size | 65 s | 58 s | 312 s | 289 s |
| Decode, 2K prompt | 233 tok/s | 234 | 270 | 264 |
| Decode, 245K in context | 249 tok/s | 256 | 173 | **137** |
| Prefill, 32K prompt | 22,978 tok/s | 25,849 | 3,353 | **7,935** |
| First token, 245K prompt | 12.0 s | 10.7 s | 87.9 s | **38.2 s** |
| Peak VRAM in speed test | 88 GiB* | 88 GiB* | 26.2 GiB | **45.6 GiB** |
| Canyon flight / physics / CAPTCHA / voxel | 8.5 km / 13 / 63 / failed twice | 4.9 km / 9 / 67 / built | 4.0 km / 5 / [FILL IN] / built (blind) | 32.1 km / 11 / 60 / built |
`*` vLLM reserves most of the card. Strata numbers except CAPTCHA are 0.2.27 (couldn't read pictures); 0.1.75.1 claims picture support + 1.5–4x long-prompt speed, not re-measured. BF16 failed voxel build twice (18K thinking tokens then no file; tool call inside thinking); FP8 worked. IQ4_XS 32.1 km is one flight (best of 8 models on that test, not a 4-bit-is-better claim).
- **Quality same band**: ~150 of 900 BFCL answers flip between any two runs while totals stay within 3 → gaps are noise. vLLM prefill 3–8x faster than the other two; GGUF 3.5x smaller than BF16. Short-prompt decode 230–270 tok/s for all; at 245K llama.cpp drops to 137, Strata 173, vLLM ~250. **88–93% of generated tokens are thinking**; CAPTCHA took FP8 3 h / 2.0M thinking tokens, IQ4_XS 5.2 h / 3.2M; Strata 910K tokens for 5/30 vs BF16 488K for 13.
- **Picks**: ≤48 GB → IQ4_XS on llama.cpp; 24/32 GB → Strata Balanced; 96 GB → FP8 on vLLM; skip BF16. Next: Basalt (DFlash 2 drafter). Links: https://youtu.be/d2KGh2i5lQQ , https://lukaszgawenda.com/benchmarks/#qwen4-35b-a3b-four-ways .
- **Comments**: "that 245k prefill gap (10.7s vllm fp8 vs 38s llama.cpp and 88s strata) is the real takeaway if you're doing anything agentic" (mr_andrey_isachenko); BF16→8-bit near-identical at temp 0 (Jorlen); 64 GB RAM + RTX 3090 24 GB user asks which model/method — unanswered in rendered comments (Beginning-District69); GSQ-RCO requested, not yet run (tautality / FantasticNature7590).

### 2.3 Impressions + Radeon Vulkan data (1ycr0wi)
- Post: "first model at this scale that actually feels like a frontier model... doesn't hallucinate, doesn't overthink... faster than Qwen 3.8 27B." Comments mostly balanced/skeptical: not frontier vs Opus/Haiku 5.5; "every Qwen release" pattern; but "clearly better than 3.8 27B, rivals QFN at a faster speed" (LostTheElectrons, 57); one-shot 2000+ lines of C++20 (Zettinator); strong at vision-based computer use (megadonkeyx); overthinking complaints (bruns20, mailto_devnull); 3070 Ti 32 GB RAM + i5-12600K question unanswered in rendered comments (daweinah).
- **Radeon AI PRO R9700 32 GB + llama.cpp Vulkan** (C8 martini_and_tease, 21 pts): GMKtec NucBox M7 Ultra (Ryzen 7 PRO 6850U, 32 GB RAM) + R9700 32 GB via OCuLink, Debian 13, llama.cpp Vulkan, 220 W cap; 48 tasks × 3 reps; score/10, s/task. **Qwen4-35B-A3B UD-Q4_K_XL**: high/model-card **9.78**, 25.3 s/task (CI 9.49–10.00; 133 pass/3 fail/5 inconcl; consistency 91%); low/model-card 9.64, 22.4 s; low/server-default 9.42, 20.3 s; off/model-card 8.54, 17.1 s; off/server-default 8.30, 10.5 s. Top: Qwen3.8-27B Q6_K low 9.93, 37.0 s; Qwen3.8-27B UD-Q5_K_M low 9.85, 38.1 s; ThinkingCap-Qwen3.8-27B Q6_K low 9.78, 28.5 s; Ornith-1.5-35B Q4_K_M low 9.57, 24.1 s. Caveat: single user's homelab, 48 tasks × 3 reps, not RX 6600M; 35B-A3B was faster per task than dense 27B at similar scores, though thinking settings differ.

### 2.4 Open-source commitment (1xm28e6)
- Selftext: after rumours Qwen4 would be the last open-weight series and later API-only, Qwen Head **Liu Dayi Heng** states **Qwen 4.0 and Qwen 5.0 will continue to be open source**; 3B+ cumulative downloads, 460+ open models, 300k+ derivatives. Thread capture Nov 5: 4910/545; listing Dec 1: 5402/591.
- Comments: mostly supportive; "open weight vs open source" caveat (nanihikaru01); "no statement is final" (KneelB4S8n); **Qwen3.8-Flash-Next works on unified memory and mixed dGPU+RAM systems quite well** (feelspeaceman, 70); 256 GB DDR5 price joke. Relevance: qwen4exp is on an open-weight family the vendor says continues through Qwen4/Qwen5; Qwen4.5/Next/5 open is commenter expectation, not vendor commitment.

### 2.5 Coverage of requested topics
| Topic | Present? | Evidence / caveat |
|---|---|---|
| Qwen4-35B-A3B / GSQ-RCO / quant benchmarks | **Yes** | 1ye58hn selftext+comments; 1yedmpg selftext; 1y9fk0i selftext |
| IQ3_XXS / BF16 / FP8 / Strata / GGUF | **Yes** | 1ye58hn (IQ3_XXS 99.6%, IQ3_S 99.1%, IQ2_S 96.8%); 1yedmpg (BF16/FP8/Strata/IQ4_XS) |
| llama.cpp CPU optimization / threading | **No** | only llama.cpp b12977, Vulkan, long-context 137 tok/s; no CPU thread-count/tuning content |
| MoE inference / expert offload / RAM+VRAM hybrid | **Partial** | n-gram table + token embedding in system RAM; 11.88–15.11 GB GPU portion; Strata n-gram RAM/26.2 GiB VRAM vs GGUF n-gram SSD/45.6 GiB; QFN on unified memory/mixed dGPU+RAM; no explicit expert-offload scheme |
| Speculative decoding | **Yes** | MTP Q4_K 0.49 GB, 1.1–1.3x; 2 draft tokens in 1yedmpg; `--spec-type draft-mtp --spec-draft-n-max 3`; llama.cpp Strix Halo spec decode reported broken for QFN (1y9fk0i comment); Basalt DFlash 2 upcoming, no numbers |
| Vulkan / AMD performance | **One data point** | R9700 32 GB Vulkan llama.cpp Qwen4-35B-A3B UD-Q4_K_XL 9.78/10, 25.3 s/task; no RX 6600M/6600 XT data |
| Muse-Glimmer | **No** | 0 mentions in snapshots/threads; only an unrelated ad "Muse" (muse.ai) in thread pages |
| Qwen3-30B-A3B / Qwen3.5-MoE / ERNIE MoE | **No** | only Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen3.6-27B/35B mentioned |

## 3. Thread fetch status
Fetched via Wayback (`id_` raw captures; thread score/comments are at capture time, 25 comments rendered each):
- **1ye58hn** — 2026-12-06 19:01:56 UTC; 811/167; full selftext + 25 comments.
- **1yedmpg** — 2026-12-06 19:51:46 UTC; 200/59; full selftext + 25 comments.
- **1ycr0wi** — 2026-12-06 11:07:34 UTC; 1532/596; selftext + 25 comments.
- **1y9fk0i** — 2026-12-06 11:09:13 UTC; 875/320; selftext + 25 comments.
- **1xm28e6** — 2026-11-05 03:05:53 UTC; 4910/545; selftext + 25 comments.

Not fetched / blocked: **1yczz8a** (IA CDX 503/timeout twice); **1xuvexw** and **1y9pnfw** (off-topic, not attempted). Direct reddit 403; pullpush returned empty for 1ye58hn; arctic-shift 500; IA intermittently 503. Note: plain Wayback captures of these threads are 3.5 KB js-challenge pages; the content is in the `?js_challenge=1...&solution=...` captures (raw URLs below).

```
https://web.archive.org/web/20261206190156id_/https://www.reddit.com/r/LocalLLaMA/comments/1ye58hn/release_qwen4_35b_a3b_gsqrco/?solution=e8b8243bc9714706e8b8243bc9714706&js_challenge=1&jsc_token=2824be10929bdc604753c70a67a1c331f24448d8ceefb6901cd7d681f8cad3b9&jsc_orig_r=
https://web.archive.org/web/20261206195146id_/https://www.reddit.com/r/LocalLLaMA/comments/1yedmpg/which_qwen435ba3b_should_you_run_i_tested_bf16/?solution=26742e35dc68356a26742e35dc68356a&js_challenge=1&jsc_token=2824be10929bdc604753c70a67a1c331969bcb5a4c60153969c4e512a9395dec&jsc_orig_r=
https://web.archive.org/web/20261206110734id_/https://www.reddit.com/r/LocalLLaMA/comments/1ycr0wi/qwen_4_35b_a3b_is_the_first_model_at_this_scale/
https://web.archive.org/web/20261206110913id_/https://www.reddit.com/r/LocalLLaMA/comments/1y9fk0i/qwen44b_27b_and_35ba3b_spotted_across_multiple/
https://web.archive.org/web/20261105030553id_/https://www.reddit.com/r/LocalLLaMA/comments/1xm28e6/official_statement_qwen_models_will_stick_to_open/?solution=582dff4bd53812c5582dff4bd53812c5&js_challenge=1&jsc_token=2824be10929bdc604753c70a67a1c33109cfec12d628503c21476057640bb71d&jsc_orig_r=
```

## 4. Recommendations for inferdna2 (top 5 + bonus)
Tags: **[E]** = supported by fetched Reddit content; **[R]** = project-specific/general reasoning. Local facts from `docs/ENGINE_FLOW.md` §4, `README.md`, `docs/PRIOR_ART.md`.

1. **[E] Make the qwen4exp n-gram/PLE table a first-class host-RAM/mmap object; budget 21.76 GB (Q8_0) or 40.96 GB (BF16), plus 1.02 GB BF16 token embedding, never VRAM.** The publisher says the 20.5B-param table is a system-RAM lookup and its type changes neither VRAM nor speed; only 11.88–15.11 GB of the IQ2_S–IQ3_S files go to the GPU (the 0.49 GB MTP layer is in every file and loaded only when enabled). Our flow report already matches (PLE 20,752 MiB; 35,560 MiB total = 15.54 GB IQ3_XXS + 21.76 GB n-gram), so this is confirmation, not a new model. **[R]** On the RX 6600M 8 GB the 14.03 GB IQ3_XXS GPU portion cannot fit; plan weight/expert streaming + CPU share, and test resident vs mmap PLE (21.76 GB is a hard RAM floor; 32 GB machines are tight with OS/KV, 64 GB comfortable). A 40.96 GB BF16 table is not viable on 32 GB.
2. **[E] Add qwen4exp MTP (Q4_K, 0.49 GB) and tune 2–3 draft tokens.** Publisher reports **1.1–1.3x** generation in a short test; 1yedmpg used 2 draft tokens on all four engines; llama.cpp flags `--spec-type draft-mtp --spec-draft-n-max 3`. Our flow lists MTP blk.40 as missing; qwen35moe MTP already has high acceptance (81.2%) but sequential verify gave only parity — qwen4exp needs batched verify to turn acceptance into speed. **[R]** On 8 GB memory-bound decode the gain may be below 1.1–1.3x; measure. Caution: a 1y9fk0i comment reports llama.cpp spec decode broken on Strix Halo for Qwen3.8-Flash-Next, so validate on AMD/Vulkan; our own MTP avoids llama.cpp's bug but must be verified.
3. **[E] Target IQ3_XXS as the primary qwen4exp quant (3.25 bpw, 15.54 GB file, 14.03 GB GPU, 99.6% of base), with IQ3_S (99.1%) if it fits and IQ2_S/Q2_K_XL (96.8%/97.7%) as fallbacks.** Community: IQ3_XXS≈IQ3_S is noise, and on Qwen3.6 35B IQ3_XXS sometimes beat Q4 with >2x speed. Finish the missing grouped IQ MoE types (IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S) + QSA selection/sparse attention + wiring; verify against `GSQ-RCO-eval` and llama.cpp #33626. **[R]** Check RCO's stated expert ladder **Q1_0–IQ3_S** against our histogram (IQ1_M:2, IQ2_XXS:11, IQ2_XS:9, IQ3_S:66, BF16:78): if we later add IQ2_S/Q2_K_XL builds, Q1_0 may be a new type to support.
4. **[E] Make long-context prefill and long-context decode the primary benchmark/optimization target; llama.cpp's long-context drop is the opening.** 1yedmpg: llama.cpp IQ4_XS 32K prefill **7,935 tok/s** vs vLLM 22,978–25,849; first token at 245K **38.2 s** vs 10.7–12.0 s; decode at 245K **137 tok/s** vs 264 at 2K and ~250 for vLLM; 88–93% of output tokens are thinking; the commenter calls the 245K prefill gap the real agentic takeaway. **[R]** On 8 GB + 16 threads, prefill/CPU and KV/VRAM will dominate: benchmark qwen4exp at 32K/245K-style prompts against llama.cpp b12977/#33626, use prompt-prefix snapshots and q4 KV, and treat the long-context decode drop as a differentiator. Our Muse prompt GEMM is now within ~1.20x of llama's time (round 78: 4.73–5.18 s vs 4.06–4.20 s, still ~20% slower); qwen35moe grouped prefill is the analogous read lever.
5. **[E] Validate qwen4exp on RX 6600M Vulkan early; 35B-A3B is the right MoE bet over dense 27B for this target.** R9700 32 GB Vulkan llama.cpp: Qwen4-35B-A3B UD-Q4_K_XL **9.78/10 at 25.3 s/task** (high) and 9.42 at 20.3 s/task (low), vs Qwen3.8-27B Q6_K 9.93/10 at 37.0 s/task (low); 35B-A3B is near quality and faster per task (single user's homelab, different thinking settings). **[R]** R9700 has 4x the VRAM of the RX 6600M, so expect heavy offload: IQ3_XXS + PLE in host RAM + expert LRU/CPU share; validate RDNA2 Vulkan and track llama.cpp #33626 / issue 31072 and ROCm/aiter PR 8940 for Qwen4 op coverage. Our qwen35moe Vulkan expert cache + Qwen4 GDN/QSA primitives are the base; qwen4exp forward, QSA selection/sparse attention and grouped IQ MoE are the gaps.
6. **[E] Bonus — eval methodology and roadmap.** Qwen4-35B-A3B is noisy (3B active): ~150/900 BFCL answers flip between runs, IQ3_XXS vs IQ3_S is noise; use multi-run CIs, tool-use + long-context needles + agentic tasks rather than single-run perplexity, and don't chase sub-3-point deltas. Qwen4.0/Qwen5.0 open-source statement lowers roadmap risk for qwen4exp and future Qwen4.x/Next/5; no Muse-Glimmer signal in these snapshots, so nothing here changes the Muse plan.
