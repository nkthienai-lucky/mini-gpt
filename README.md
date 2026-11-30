# Mini-GPT — Stage 2

Educational decoder-only GPT trained from scratch on the tiny Shakespeare corpus. This is the Stage 2 project from the AI Engineer Roadmap: the goal is to understand Transformer internals, not to replace the Stage 1 API chatbot.

**🟢 Live demo: https://mini-gpt-m48o.onrender.com/** (Render free — first load after idle may take ~50s to wake)

## Scope

The baseline includes:

- character-level tokenization;
- a contiguous 90/10 train/validation split;
- manually implemented causal multi-head self-attention;
- pre-norm Transformer blocks with residual connections, LayerNorm, and GELU MLP;
- next-token cross-entropy training;
- temperature/top-k sampling; and
- a reproducible uncached versus KV-cached generation benchmark.

It intentionally does not include BPE-model serving, Vietnamese data, RoPE, LoRA/QLoRA serving, RAG, chat instruction tuning, or the QLoRA adapter in the web demo.

## Environment setup

The supported workflow is WSL2 Ubuntu with the roadmap environment:

```bash
cd /mnt/d/Thien/Code/mini-gpt
source ~/ai-roadmap/.venv/bin/activate
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The same commands work on CPU when CUDA is unavailable. Dependencies are split in two files:

- `requirements.txt` — what the deployed web demo needs: `gradio`, `numpy`, `huggingface_hub`. **No torch.**
- `requirements-train.txt` — training, tests and weight export: `-r requirements.txt` plus `torch`, `regex`, `pytest`. `requirements-notebook.txt` and `requirements-lora.txt` build on it.

```bash
# Serve the demo only (numpy inference)
python -m pip install -r requirements.txt

# Train, run the full test suite, export weights (CPU-only torch wheel shown)
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-train.txt
```

The baseline corpus is `data/input.txt`, downloaded from Karpathy's tiny Shakespeare source:

`https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`

SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`

## Project structure

```text
mini-gpt/
├── config.py       # one Config dataclass for model/training/sampling defaults
├── data.py         # character tokenizer, contiguous split, random windows
├── model.py        # manual attention, Transformer block, MiniGPT, generation
├── train.py        # training loop, evaluation, CLI
├── checkpoint.py   # portable model/tokenizer/optimizer metadata
├── benchmark.py    # CPU/CUDA-safe generation timing
├── sample.py       # generation and benchmark CLI
├── tokenizer.py    # torch-free CharVocab used by the numpy serving path
├── infer_np.py     # numpy forward pass, KV cache, sampling, .npz load/save
├── hub.py          # Hub download of the original .pt (export/notebook/old build command)
├── webapp.py       # framework-free web demo logic (sanitization, weights loading)
├── app.py          # Gradio interface served on Render
├── gradio_components.py  # LenientSlider: API-safe slider preprocessing
├── weights/        # shakespeare-step5000.npz: float32 weights served by the demo
├── requirements.txt / requirements-train.txt  # serving vs training dependencies
├── render.yaml     # Render free deploy config
├── measurements/   # deploy-torch.json, deploy-numpy.json (local deploy measurements)
├── data/input.txt  # tiny Shakespeare baseline corpus
├── notebooks/       # attention_explained.ipynb (Vietnamese walkthrough)
├── tests/           # data, model, training, checkpoint, sampling, web tests
└── scripts/         # smoke, tokenizer comparison, hub publish, npz export, deploy measurement, e2e check
```

## Architecture and tensor shapes

For batch `B`, sequence length `T`, embedding size `C`, heads `H`, and head size `D=C/H`:

```text
idx                         (B, T)
  └─ token + learned position embeddings  (B, T, C)
       └─ LayerNorm → manual causal attention
            Q, K, V         (B, H, T, D)
            QKᵀ / √D        (B, H, T, T)
            causal mask → softmax → weights @ V
       └─ residual addition  (B, T, C)
       └─ LayerNorm → Linear(C, 4C) → GELU → Linear(4C, C)
       └─ residual addition  (B, T, C)
  └─ final LayerNorm → language-model head  (B, T, vocab_size)
```

The core does not use `nn.Transformer`, `nn.MultiheadAttention`, or `scaled_dot_product_attention`; the Q/K/V, scaling, mask, softmax, and weighted-value operations are visible in `model.py`.

## Train

A short CPU run is enough to verify the pipeline:

```bash
python train.py \
  --data data/input.txt \
  --device cpu \
  --max-steps 20 \
  --eval-interval 10 \
  --checkpoint checkpoints/smoke.pt
```

For a longer run, use CUDA when available and keep the checkpoint outside Git:

```bash
python train.py --device cuda --checkpoint checkpoints/shakespeare.pt
```

The baseline config uses a 128-character context, 4 layers, 4 heads, 128-dimensional embeddings, AdamW, and a learning rate of `3e-4`. Training evaluates both splits periodically and writes the requested checkpoint plus `latest.pt` and validation-best `best.pt`. In the verified 20-step CPU smoke run, train loss decreased from `4.2373` to `3.2229`.

Verified CPU evaluation log for that run:

| Step | Train loss | Validation loss |
|---:|---:|---:|
| 0 | 4.2373 | 4.2389 |
| 10 | 3.5020 | 3.5188 |
| 20 | 3.2229 | 3.2345 |

The last row is measured after the 20th (final) update, on exactly the weights saved to `smoke.pt` (re-run on CPU 2026-11-30 after the final-evaluation fix; steps 0 and 10 are unchanged). Before the fix the last evaluation ran at step 19, before that update, and reported `3.2459` / `3.2572`.

A short continuation generated from `checkpoints/smoke.pt` with prompt `To `, greedy decoding, and 32 new tokens was:

```text
To the the the t the the the the t
```

### Full training run

The complete run is 5,000 steps on the RTX 5060 (same baseline config, `--eval-interval 250`, checkpoint `checkpoints/shakespeare.pt`):

```bash
python train.py --device cuda --max-steps 5000 --eval-interval 250 --checkpoint checkpoints/shakespeare.pt
```

Selected milestones (train/validation loss):

| Step | Train loss | Validation loss |
|---:|---:|---:|
| 0 | 4.2373 | 4.2389 |
| 500 | 2.2283 | 2.2533 |
| 1000 | 1.9049 | 1.9846 |
| 2000 | 1.6111 | 1.7735 |
| 3000 | 1.4863 | 1.6802 |
| 4000 | 1.4208 | 1.6275 |
| 4999 | 1.3981 | 1.6114 |

Best validation loss `1.6075` at step 4,750 (saved as `checkpoints/best.pt`; the checkpoint metadata records `best_step=4750`). Cosine decay is fully exhausted by the end of the schedule.

Note on the last row: this run was trained before the final-evaluation fix in `train.py`, so the `4999` row was measured *before* the 5,000th optimizer update and the saved final weights (`shakespeare.pt`, step 5,000, the checkpoint published on the Hub) were never evaluated during training. Re-evaluating the published checkpoint on CPU afterwards (`estimate_loss`, seed 1337, `eval_iters=500`) gives train `1.3910` / validation `1.6110`, so the table is still representative. Current code evaluates once more after the last update and logs it as step `max_steps` (a re-run would show `5000`, not `4999`).

Sample from `checkpoints/shakespeare.pt` with the torch `sample.py` (prompt `ROMEO:`, temperature 0.8, top-k 50, seed 1337; the numpy web demo draws different text for the same seed, greedy output is identical):

```text
ROMEO:
You thank'd cowing to love the did of Banna I am
grave the gate
he art this unquit to before that end.

HENRY BOLINGBRO
```

Greedy continuation (prompt `To be, or not to be:`, temperature 0, from `checkpoints/best.pt`):

```text
To be, or not to be:
The world the shall be the world the shall be thee,
That what I was the should shall be the words,
And t
```

The output is recognizably Shakespeare-like: speaker-name headings, verse line breaks, and archaic word forms — while remaining locally incoherent at the sentence level, which is expected for a 4-layer character-level model. Note that the prompt plus generated tokens must fit within `block_size=128` (122 new tokens for a 6-character prompt).

## Generate and benchmark

```bash
python sample.py \
  --checkpoint checkpoints/smoke.pt \
  --prompt "ROMEO:" \
  --max-new-tokens 32 \
  --temperature 0 \
  --benchmark \
  --device cpu
```

`--temperature 0` selects greedy decoding, which makes cached and uncached output directly comparable. Sampling mode accepts `--temperature 0.8 --top-k 50`. Add `--no-kv-cache` to display only the uncached path.

The benchmark excludes checkpoint loading and tokenization. It runs one warmup and three timed repetitions, reports the median duration, and synchronizes CUDA immediately before/after timed work. The CPU and RTX 5060 results from verification are:

| Mode | Device | Prompt tokens | Generated tokens | Median ms/token | Tokens/s |
|---|---|---:|---:|---:|---:|
| Uncached | CPU | 6 | 32 | 1.754 | 570 |
| Cached | CPU | 6 | 32 | 1.740 | 575 |
| Uncached | RTX 5060 CUDA | 6 | 64 | 3.821 | 262 |
| Cached | RTX 5060 CUDA | 6 | 64 | 3.346 | 299 |

## Web demo

`app.py` serves the trained model as a Gradio interface (prompt, new tokens, temperature, top-k, seed, KV-cache toggle). Inference runs in **numpy** (`infer_np.py`, float32, same forward pass and explicit per-layer KV cache as `model.py`), so the deployed app never imports torch. `webapp.py` holds the framework-free logic covered by `tests/test_webapp.py`:

- unknown characters (Vietnamese diacritics, emoji) are dropped from the prompt instead of crashing the 65-character vocabulary;
- prompts longer than the context keep their tail (reserved 32 slots);
- an empty sanitized prompt falls back to `ROMEO:`;
- raw `/generate` API values are normalized before generation (prompt capped to its last 4,096 characters, float/negative token counts and top-k coerced, a cleared/`null` or out-of-range seed replaced, temperature clamped to `[0, 2]`), so malformed requests return text instead of a server error; the sliders are `gradio_components.LenientSlider`, because a stock `gr.Slider` rejects `null`/out-of-range API values (e.g. `top_k=None` from `gradio_client`) before the handler runs — they now pass `null` through to the normalization above and clamp numbers to the slider range;
- the served weights are the committed `weights/shakespeare-step5000.npz` (3,334,000 bytes), exported from the verified 5,000-step `.pt` (Hub commit `d33c672c8dd52af308b1421f4dfef32157cdeba8`, source SHA-256 `9069cede13d2bd0165e71970c59ad5490feb6d609ee488f1f7f81ae97d4d570f`). The file records its source revision and source hash, the parameter names match the torch `state_dict`, and it is loaded with `np.load(allow_pickle=False)` after its own SHA-256 (`webapp.WEIGHTS_SHA256`, `8b560b22dce7cda2f0e24a3d1b245f1650f87afc716872317780aba7368bd1b6`) is checked at startup. A missing file, a wrong hash or a pickled object fails at startup, not on the first request (`MINIGPT_WEIGHTS` points at another file; the hash check is skipped for an override). No `torch.load` is involved.
- parity with the torch model on the real checkpoint: max |Δlogits| 3.1e-5 (limit 1e-4), smallest top-1/top-2 margin on the reference path 1.07e-3, and greedy output matches torch for 96 tokens with and without the KV cache. **Greedy output matches the torch version; sampled output for a given seed does not**, because numpy's generator replaces torch's. Temperatures below 1e-6 are treated as greedy.
- `hub.py` (re-exported by `webapp`) still holds `ensure_checkpoint()`, which downloads the original `.pt` from the Hub when missing, pinned to the same commit (`HF_REVISION`); `MINIGPT_CHECKPOINT_REVISION` overrides it (another commit hash, a tag, or `main`). The demo itself does not call it; it is used for exporting new weights, by the notebook, and by the old Render build command (see Deploy). An existing local file is used as-is, without checking its revision.

Run locally:

```bash
python app.py    # http://127.0.0.1:7860
```

End-to-end server check (start, poll, exercise the `/generate` API, stop):

```bash
bash scripts/e2e_check.sh
```

### Deploy

**Live: https://mini-gpt-m48o.onrender.com/** (Render free, Singapore region). The repo now ships the exported weights (`weights/shakespeare-step5000.npz`, 3.3 MB), so the recommended build is just `pip install -r requirements.txt`, which downloads nothing from the Hub. The live service still runs the old build command (explained below). The original `.pt` still lives at [Thienpkae/mini-gpt-shakespeare](https://huggingface.co/Thienpkae/mini-gpt-shakespeare) (model repos stay free; Gradio *Spaces* would require HF Pro) and `checkpoints/` stays gitignored.

Deploy steps (manual Web Service flow — the manual form does not read `render.yaml`, only Blueprints do):

1. Push to GitHub (Render deploys from the Git repo).
2. Create a **Web Service** on [render.com](https://render.com) → connect the repo → fill:
   - Build: `pip install -r requirements.txt`
   - Start: `GRADIO_SERVER_NAME=0.0.0.0 python app.py`
3. Wait for the build (installs gradio and numpy only) → take the public URL.

The existing service was created through the manual form, which does not read `render.yaml`, so its dashboard still has the **old build command** (`pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt && python -c "from webapp import ensure_checkpoint; print(ensure_checkpoint())"`). That command keeps working with the new code: it now installs only the new `requirements.txt` (the extra index is unused) and still downloads the `.pt` that the app no longer reads (measured below as `numpy-old-cmd`). Changing the dashboard build command to `pip install -r requirements.txt` is recommended, not required: it drops the useless download and the Hub dependency at build time. The service was not changed as part of this work.

Verified in production with the torch version: root HTTP 200; `/generate` API greedy output matches local (`ROMEO:` → `I will not the sent of the sent of the seems...`); Vietnamese+emoji prompts sanitize to the 65-char vocabulary without crashing; no-KV-cache mode works.

Bumping the checkpoint (after uploading a new `shakespeare.pt` with `scripts/publish_checkpoint.py`). Use the training venv (`requirements-train.txt`) for steps 2–5:

1. Read the new commit: `curl -s https://huggingface.co/api/models/Thienpkae/mini-gpt-shakespeare | python -c "import json,sys; print(json.load(sys.stdin)['sha'])"`.
2. Verify that exact revision before pinning it: `MINIGPT_CHECKPOINT=/tmp/check/shakespeare.pt MINIGPT_CHECKPOINT_REVISION=<sha> python -c "from webapp import ensure_checkpoint; print(ensure_checkpoint())"`, then `python sample.py --checkpoint /tmp/check/shakespeare.pt --prompt "ROMEO:" --temperature 0 --device cpu`.
3. Update the revision and source hash: `HF_REVISION` in `hub.py` (the code default; `scripts/export_npz.py` imports it from there), `SOURCE_SHA256` in `scripts/export_npz.py`, and `MINIGPT_CHECKPOINT_REVISION` in `render.yaml`; `tests/test_hub.py` fails if `hub.py` and `render.yaml` disagree. The code default is what matters for the existing Render service, because `render.yaml` envVars are only read by Blueprints; if `MINIGPT_CHECKPOINT_REVISION` is set in the Render dashboard, update or delete it there too.
4. Re-export the weights: `python scripts/export_npz.py --checkpoint /tmp/check/shakespeare.pt --out weights/shakespeare-step5000.npz` (rename the file if the step changed, and update `DEFAULT_WEIGHTS` in `webapp.py` and `RUNTIME_FILES` in `scripts/deploy_space.py`). The script prints the new SHA-256. `np.savez` embeds zip timestamps, so every re-export changes the hash: **update `WEIGHTS_SHA256` in `webapp.py` after each export** (the app refuses to start on a mismatch).
5. Re-run the parity tests (`pytest tests/test_infer_parity.py`, needs torch) and the full suite in both venvs.
6. Push to `main`; Render rebuilds with the new weights. The `.npz` is committed, so no Hub download happens at build time.

Pinned revision verified 2026-11-30: `d33c672c` holds `shakespeare.pt` (SHA-256 `9069cede13d2bd0165e71970c59ad5490feb6d609ee488f1f7f81ae97d4d570f`, step 5000, best val loss 1.6075); greedy `ROMEO:` output matches the production output above, and the numpy version reproduces the same greedy output (`measurements/*.json`).

#### Measured: torch vs numpy deploy

Produced with `bash scripts/measure_deploy.sh <label> <out.json>` (fresh `uv` Python 3.12 venv, timed build command, `du` of everything the build writes sampled every 0.5 s, then `app.py` served and called 5 times with `ROMEO:`, 96 tokens, greedy, seed 1337). `measurements/deploy-torch.json` is the previous torch build; `measurements/deploy-numpy.json` has the numpy version built with the old dashboard command (`numpy-old-cmd`) and with the new one (`numpy`). **These are local measurements on a WSL2 development machine, not numbers from Render**, and install time depends on the network at the time of the run (the two numpy builds install identical packages: 67.1 s vs 32.1 s).

| Metric | torch | numpy, old build command | numpy, `pip install -r requirements.txt` |
|---|---:|---:|---:|
| Install time (s) | 98.1 | 67.1 | 32.1 |
| site-packages | 1,234.8 MB | 319.1 MB | 319.1 MB |
| pip cache | 315.0 MB | 92.2 MB | 87.6 MB |
| Peak build disk | 1,852.6 MB | 493.8 MB | 489.0 MB |
| Checkpoint downloaded at build | included in peak build disk | 10.0 MB | 0 |
| Startup to HTTP 200 (s) | 2.89 | 3.77 | 2.01 |
| RSS peak (VmHWM) | 354.1 MiB (362,588 kB) | 147.2 MiB (150,736 kB) | 147.0 MiB (150,520 kB) |
| `/generate` median (ms) | 208.2 | 108.0 | 108.6 |
| torch installed | yes | no | no |

The greedy output is identical in all three records. Peak build disk includes the venv, the pip cache and any downloaded checkpoint; the persistent file in the repo is the 3.3 MB `.npz` (the original `.pt` is 10.0 MB).

HF Spaces note: creating a Gradio Space returned `402 Payment Required` on the free tier (2026) — free accounts get **static** Spaces only, which cannot run this Python app; Render free is the working alternative.

## Tokenizers: char vs BPE

The baseline model uses a character-level tokenizer (vocab 65). `bpe.py` adds a hand-written byte-level BPE (Karpathy `minbpe` style, no tokenizer libraries): `BasicTokenizer` (pure merge loop) and `RegexTokenizer` (GPT-4-style pattern pre-splitting, so merges never cross part boundaries). Compare them on the corpus:

```bash
python scripts/compare_tokenizers.py --data data/input.txt --vocab-size 500
```

Measured on the tiny Shakespeare corpus (1,115,394 chars ≡ bytes, all ASCII):

| Tokenizer | ids for full corpus | ratio vs char-level |
|---|---:|---:|
| char-level (the baseline) | 1,115,394 | 1.000 |
| Basic BPE (vocab 500) | 574,057 | 0.515 |
| Regex BPE (vocab 500) | 553,176 | **0.496** |

English sample boundaries (Regex BPE): `[F][ir][st][ C][it][i][z][en][:] …` — frequent words become multi-character tokens while rare letters stay solo.

Vietnamese sample boundaries, after training only on English: `[X][in][ c][h][�][�][o][,] …` — diacritics shatter into raw bytes (`�`), because the ASCII corpus never offered Vietnamese byte pairs to merge. This is the point of the exercise: **byte-level BPE never breaks on unseen text** (roundtrip still holds exactly, every byte has a token), but compression quality for a language depends entirely on that language appearing in the training data. A production multilingual tokenizer (Qwen, GPT-4) trains merges on many languages so `à`, `ễ` etc. become single tokens; a char-level Vietnamese tokenizer would instead need a codepoint vocabulary with no sub-word structure at all.

The exact values vary by machine; the command records the conditions in its JSON output. CPU timing is sufficient when CUDA is unavailable. When CUDA is available, run the same command with `--device cuda` and record the GPU result.

## LoRA/QLoRA exercise

`lora/` adds the stage-2 bonus: QLoRA fine-tuning of `Qwen/Qwen3.5-0.8B` (HF weights, 4-bit NF4) to always answer Vietnamese AI questions in the fixed JSON schema `{"answer", "reason", "lang": "vi"}` — behavior shaping, not knowledge injection (knowledge is RAG's job, stage 3).

```bash
pip install -r requirements-lora.txt  # peft, transformers, bitsandbytes (CUDA only)
python -m lora.train_lora            # 264 micro-batches (~132 optimizer steps), RTX 5060, loss 3.05 → 0.54
python -m lora.evaluate_lora         # before/after on 30 held-out questions
```

Measured (greedy decoding, same 30 held-out questions; the questions are new, but the reference answers reuse the topics seen in training, so this measures format compliance, not knowledge):

| Phase | n | parse_ok | schema_ok | schema_rate |
|---|---:|---:|---:|---:|
| Base 4-bit (before) | 30 | 0 | 0 | 0.00% |
| + LoRA adapter (after), original run | 30 | 28 | 28 | **93.33%** |
| + LoRA adapter (after), re-measured 2026-11-30 | 30 | 27 | 27 | **90.00%** |

The re-measurement used torch 2.15 / transformers 5.24 / peft 0.22 / bitsandbytes 0.50 on an RTX 5060. Training the pre-fix commit `10313d8` and the current code in that same environment both gave 27/30 (final train loss 0.52 and 0.51), so the one-sample difference from the original 28/30 comes from the library/kernel versions, not from the code changes. With n=30, one sample is 3.3 points: treat the result as roughly 90-93%.

- Adapter: r=16, α=32, dropout 0.05, targets q/k/v/o_proj — **1,081,344 trainable of 753,474,368 params (0.14%)**, ~4.3 MB on disk (1,081,344 fp32 params) vs ~600 MB base. The base weights are untouched: the adapter is the whole behavioral delta.
- Before: model answers in free-form markdown prose (typical instruct style). After: compact Vietnamese JSON with exactly the three keys.
- The 2 remaining failures are instructive: one degenerates into a repetition loop inside `reason`; one switches to English — format learned ≠ fluency guaranteed on every phrasing.

Quoted before/after (held-out question "Số tầng và số head ảnh hưởng gì đến model?"):

```text
before: "Chào bạn, đây là một câu hỏi rất quan trọng trong lĩnh vực **Deep Learning**..."
after:  {"answer": "Self-attention là cơ chế quan trọng trong RNN và transformer tự mình
         làm attention.", "reason": "Tự mình làm attention nên model hiểu ngữ nghĩa chính
         xác hơn...", "lang": "vi"}
```

Training notes: assistant-only loss masking (prompt tokens labeled −100); 3 epochs, batch 4 × grad-accum 2, AdamW lr 1e-4, ~6 min wall-clock. Two `apply_chat_template` pitfalls were hit and fixed with regression tests: with fast tokenizers `tokenize=True` returns Encoding lists / `BatchEncoding`, not plain id tensors — always render the template as a string and `.encode()` it, or take `.input_ids` explicitly (`lora/train_lora.py`, `lora/format_metric.py`).

## Notebook: Attention explained by code

[`notebooks/attention_explained.ipynb`](notebooks/attention_explained.ipynb) walks through causal multi-head self-attention step by step, in Vietnamese, using the repo's own `model.py` (so it needs torch: install `requirements-notebook.txt`) and the real 5,000-step checkpoint fetched with `webapp.ensure_checkpoint()` (pinned Hub revision; falls back to random weights offline). It covers Q/K/V projection, head split/merge, scaled dot-product scores and the `√D` variance argument, the causal mask, softmax, the weighted sum, an `assert_close` of the manual implementation against `CausalSelfAttention` and of a full manual forward pass against `model(idx)` logits, attention heatmaps for all 16 heads on a real prompt (layer 0 averages the prefix, layer 1 looks at the previous characters, a layer-2 head points at the first character of the current word, another sinks onto the `\n` after `ROMEO:`), an O(n²) size/timing table, and KV-cache equivalence checks (incremental logits and greedy generation with/without cache).

The committed notebook is executed, so outputs are visible on GitHub. To re-run it:

```bash
python -m pip install -r requirements-notebook.txt   # torch (via requirements-train.txt) + jupyter + matplotlib, not needed for the demo
jupyter nbconvert --to notebook --execute --inplace notebooks/attention_explained.ipynb
```

## Why attention is O(n²)

For `n` tokens, `QKᵀ` computes a score for every query/key pair, producing an `n × n` attention matrix. The attention score computation therefore costs `O(n² · d)` and the score matrix uses `O(n²)` memory. Doubling context length roughly quadruples this part of the work.

## What does KV cache save?

During autoregressive decoding, the historical keys and values do not change. Without a cache, every new token recomputes K and V for the entire prefix. With the explicit per-layer KV cache in this project, the prompt is processed once; each subsequent step computes Q/K/V only for the new token, appends its K/V to the cache, and attends against the stored history. This saves repeated K/V projection work, at the cost of memory proportional to layers, heads, head dimension, and cached tokens.

## Verification

Run the full CPU workflow:

```bash
bash scripts/smoke.sh
```

`smoke.sh` trains, so it needs the training environment. Or run only tests:

```bash
pytest -q
```

The suite has 155 tests. In the training venv (CPU torch, no peft) 151 pass and 4 skip (LoRA tests need peft/transformers/bitsandbytes or CUDA). In the serving venv (`requirements.txt` + pytest, no torch) 105 pass and 2 skip; the torch parity tests are skipped there. In that torch-free venv `conftest.py` also skips collecting the torch-dependent test modules, so fewer tests are collected there than the total above. Together they cover tokenizer/data validation, shapes and gradients, causal masking, cache equivalence, overfit/loss reduction, checkpoint portability, deterministic generation, context overflow, benchmark metadata, CLI context budget, and web-demo sanitization/input-normalization/hub-fetch behavior, numpy-versus-torch parity, and weights-file validation.

## Limitations and follow-up backlog

- A char-level vocabulary is educational but inefficient for real text, especially Vietnamese.
- The baseline is not instruction-tuned; the 5,000-step model produces recognizable Shakespeare structure but sentence-level incoherence.
- Learned positional embeddings are used first; RoPE is a follow-up comparison.
- Training the BPE tokenizers on Vietnamese data (instead of ASCII-only Shakespeare) is a follow-up experiment; the comparison script already shows the failure mode.
- LoRA/QLoRA fine-tuning: done for `Qwen3.5-0.8B` (see "LoRA/QLoRA exercise"); merging the adapter into a GGUF for Ollama serving is a possible follow-up.
- LoRA dataset: `lora/data/train.jsonl` has 350 rows but only about 107 unique question/answer pairs (padded by duplication), so training sees repeats and the held-out eval questions share topics with training.
- LoRA eval topic mappings between eval questions and reference answers are imperfect in places; the 90-93% figure measures JSON format compliance, not answer correctness.
- LoRA training masks the loss to the assistant answer, but the mask after the answer (terminator and trailing template tokens) has not been verified against the Qwen3.5 chat template.
- LoRA targets `q/k/v/o_proj`; whether this covers all attention layers of Qwen3.5 (which may mix other layer types) has not been verified.
- `max_steps` / "264 steps" in LoRA training count micro-batches (batch 4); with grad-accum 2 that is about 132 optimizer steps.
- Integration with `chatbot-cli` is intentionally deferred until the internals project is complete.
