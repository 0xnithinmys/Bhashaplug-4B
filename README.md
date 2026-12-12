# BhashaPlug

**Turn any Indian website into 8 Indian languages with one line of code, and never break the website.**

- **Live demo:** https://huggingface.co/spaces/Nithin9585/BhashaPlug
- **Model:** [Hugging Face](https://huggingface.co/Nithin9585/BhashaPlug-4B) | [Kaggle](https://www.kaggle.com/models/nithin958595/bhashaplug-4b)

## The problem

Most Indian websites are in English, but most Indians are more comfortable in Hindi, Tamil, Telugu, Bengali or another Indian language. Translating a website sounds easy, but website text is full of **hidden code**:

```
Join %s+ Million happy customers
```

`%s` is a slot the website fills with a number at run time, so visitors see "Join 50+ Million happy customers". If a translator changes `%s`, the number never appears and the visitor sees garbage. Every real website has thousands of slots like this: `%s`, `{name}`, `<b>bold</b>`, `<a href="...">links</a>`, `&nbsp;`.

**A real example from our test set.** Tamil translation of `%s+ Million`:

| | Output | What the visitor sees |
|---|---|---|
| Small AI model (Qwen3.5-4B, before training) | `%சுடர் மில்லியன்` | Broken: `%s` became `%சுடர்` ("flame"), so the number is gone |
| **BhashaPlug** | `%s+ மில்லியன்` | Correct: "50+ மில்லியன்" |

## Why other tools fail

| Tool | What goes wrong |
|---|---|
| **Google / Chrome page translate** | Translates in each visitor's browser, one piece at a time. It cuts sentences at every tag, so Indian languages (which order words differently from English) come out jumbled. The site owner can't control or fix anything. |
| **Small AI models** | Translate the code too. The base 4B model breaks code in **1.9%** of strings. |
| **Huge AI models (e.g. Qwen3.5-397B)** | Better, but still break code in **0.8%** of strings. That's about 40 broken spots on a site with 5,000 strings that contain code. They also cost money per call and need your text sent to someone else's server. |

## What makes BhashaPlug different

1. **It almost never breaks code: 0.2%**, 4 times less often than a model 100 times its size, and about 10 times less often than where it started.
2. **Broken output never reaches visitors.** A checker compares every translation with the English original. If even one tag or slot changed, the translation is rejected and the English text stays. The page can't break.
3. **It keeps brand names** like Paytm, UPI and WooCommerce as they are (brand broken: from 2.0% to 0.2%), and writes in the right script (wrong script: from 8.4% to 1.1%).
4. **It's small and free to run.** 4 billion parameters, on one GPU, on your own server. No per-call bill, and no customer text leaves your server.
5. **One line to install.** Add a `<script>` tag and a language button appears on the site:

```html
<script src="bhashaplug.js" data-server="https://your-server" data-langs="hi,ta,te,bn,mr,kn,gu,ml"></script>
```

**How it learned (no human labels, no AI judge):** the model translated 16,000 real website sentences, 4 times each. An automatic checker scored every attempt. The model was then trained to prefer its best checked attempts over its own worst ones (reinforcement learning with DPO on Adaption AutoScientist). The same checker also picks the best of 7 candidate translations at run time.

![WebLoc-Bench results](docs/screenshots/results-chart.png)

## Which websites can use it?

- **Any website** where you can add one `<script>` line: WordPress, Shopify, a hand-made HTML site, a React app. The plug-in works on the page in the browser, so it doesn't matter how the site was built.
- **Apps and backends** can call the translation server directly (`POST /translate`), for example for app menus or notification messages.
- **Best for short website text:** buttons, menus, product names and descriptions, form labels, error messages and help pages. The training data came from WordPress and WooCommerce (an online-shop plugin), which is exactly this kind of text.
- **Less tested:** long articles, marketing copy and legal or medical text. It can translate them, but have a person check them.
- **Languages:** from English into Hindi, Marathi, Bengali, Gujarati, Tamil, Telugu, Kannada and Malayalam.

## Screenshots

**Live demo** ([open it](https://huggingface.co/spaces/Nithin9585/BhashaPlug)): the results, a benchmark explorer with real outputs from each system, and a code-safety checker you can paste any translation into. The full page is in [docs/screenshots/space-full.png](docs/screenshots/space-full.png).

![Live demo on Hugging Face Spaces](docs/screenshots/space-top.png)

**Demo shop with the plug-in.** The page is full of code: `{customer_name}`, `%d`, `%1$s%%`, links, `₹{price}`. The language picker in the bottom-right corner is the whole integration.

![Demo shop page with the BhashaPlug language picker](docs/screenshots/demo-english.png)

**Translation server** (FastAPI): `POST /translate` and `GET /health`.

![Server API docs](docs/screenshots/api-docs.png)

```json
GET /health
{"ok": true, "model": "bhashaplug", "extra_models": [], "samples": 0, "backend": "openai",
 "langs": ["hi","mr","bn","ta","te","kn","gu","ml"], "cached_strings": 3}
```

**Released model:** Hugging Face and Kaggle.

| Hugging Face | Kaggle |
|---|---|
| ![Hugging Face model page](docs/screenshots/huggingface-model.png) | ![Kaggle model page](docs/screenshots/kaggle-model.png) |

## Results: WebLoc-Bench

1,600 held-out website strings (200 per language, 1,200 contain code), never seen in training. The same prompt and the same automatic checker are used for every system.

| System | Code broken | Quality chrF++ | Wrong script | Brand broken |
|---|---|---|---|---|
| Qwen3.5-4B (base) | 1.9% | 49.5 | 8.4% | 2.0% |
| Qwen3.5-397B (hosted, 100 times larger) | 0.8% | **64.2** | 4.9% | 0.9% |
| Round-2 adapter alone (greedy) | 4.3% | 39.2 | 2.4% | 0.3% |
| Round-4 adapter alone (greedy) | 2.3% | 51.4 | 2.9% | 0.8% |
| Best-of-6 (round-2 adapter only) | 0.2% | 50.4 | 1.3% | 0.2% |
| **BhashaPlug-4B system (best-of-7)** | **0.2%** | 51.6 | **1.1%** | **0.2%** |

Lower is better for code broken, wrong script and brand broken. Higher is better for chrF++.

**Round 4 (main adapter).** The round-2 adapter learned the rules but lost fluency (chrF 39.2). Round 4 trained on better "chosen" answers: for each string, the most fluent of the model's own best try, the 397B model and Adaption's Adaptive Data rewrites, as long as it passes every check. On its own, the round-4 adapter is now more fluent than the base model (51.4 vs 49.5) and breaks code about half as often as round 2. Adding it to the candidate pool (best-of-7, the shipped system) is equal or better than best-of-6 on every measure.

The 4B system breaks code **4 times less often than the 397B model** and **about 10 times less often than the base model**, and its quality is above the base (51.6 vs 49.5). **Quality is still well below the 397B model.** The reason to use it is safety and self-hosting, not top translation quality.

Per language (best-of-7):

| Lang | bn | gu | hi | kn | ml | mr | ta | te |
|---|---|---|---|---|---|---|---|---|
| Code broken | 0.0% | 0.7% | 0.0% | 0.0% | 0.7% | 0.0% | 0.0% | 0.0% |
| chrF++ | 56.6 | 52.3 | 56.4 | 53.4 | 48.6 | 48.6 | 51.1 | 45.6 |

A real example from the benchmark (Hindi):

| | Output | Code |
|---|---|---|
| English | `Change role to&hellip;` | |
| Base 4B | `भूमिका बदलें...` | Broken: `&hellip;` lost |
| BhashaPlug-4B | `भूमिका बदलें &hellip;` | Correct |

To reproduce any row, run `python -m bhasha.report results/<file>.jsonl`.

## How it works

1. **Checker** ([bhasha/verify.py](bhasha/verify.py)): fully automatic, with no human and no LLM judge.
   - Every HTML tag, placeholder, URL and entity must be copied exactly (hard gate).
   - Brand terms must be kept.
   - The output must be in the target script.
   - There must be no chatty preamble.
   - chrF++ against the human reference (training only).
2. **Adapters** (DPO on Adaption AutoScientist): the base model translated 16,000 training strings, 4 samples each. *Rejected* = the model's own worst sample, a real mistake it makes. *Chosen* (round 4) = the most fluent translation that passes every check, from the model's own best sample, the hosted 397B model and Adaptive Data rewrites. Round 2 used its own best sample or the human reference.
3. **Best-of-7 at inference** ([bhasha/select.py](bhasha/select.py)): base greedy, 4 base samples and the greedy output of the round-2 and round-4 adapters. The checker picks one without a reference: code must be exact, brands kept, the target script used, and ties go to the candidate most similar to the others (MBR consensus).
4. **Safety net:** the server and the plug-in both re-check every translation. If it changed any code, the English original is shown instead.

### Training data

- 99,332 real human translations of website strings (WordPress core and admin, WooCommerce; translate.wordpress.org, GPL).
- About 1,300 pairs were dropped because the *human* translation broke code.
- Adaption's Adaptive Data pipeline rewrote 4,793 code-heavy references. Only the 4,367 rewrites that pass every hard check are used.

## Adaption platform: Adaptive Data, AutoScientist, Visualize

- **Adaptive Data** rewrote 4,793 code-heavy reference translations (dataset `indian_web_translation`). Adaption's grade rose from 4.0 to 4.4. Our checker then kept only the 4,367 rewrites that still pass every hard check.
- **Adaptive Data, round 4:** rewrote 12,400 more training references (dataset `bhashaplug-adaptive-r4`). Rewrites that pass every check were candidates for round 4's chosen answers.
- **Hosted Qwen3.5-397B** translated all 16,000 training strings (`data/teacher/teacher.jsonl`; code broken 0.7%, chrF 64.5 on train). Its checked outputs were the main source of round 4's chosen answers.
- **AutoScientist** ran all training: an SFT probe and 4 DPO rounds on Qwen3.5-4B (LoRA). Round 4 (dataset `bhashaplug-dpo-round4`) is the main released adapter; round 2 (dataset `bhashaplug-dpo-round2`) is released alongside it for best-of-7.
- **Visualize** was used to inspect both datasets: the DPO pairs and the Adaptive Data output. The charts below are Visualize's own output. It analyses a sample of rows, so the counts are smaller than the full datasets.

**DPO dataset (`bhashaplug-dpo-round2`)**: the key check. *Chosen* answers never lose a tag or placeholder; *rejected* answers (the model's own worst samples) lose HTML tags in 14% of eligible rows. This confirms the preference pairs teach exactly what we want. Rejected answers are also longer in 6 of 8 languages, since the model tends to pad or repeat itself.

| Code lost: chosen vs rejected | Length: chosen vs rejected |
|---|---|
| ![Protected elements lost in chosen and rejected completions](docs/screenshots/visualize-dpo-code-lost.png) | ![Average completion length by language](docs/screenshots/visualize-dpo-length.png) |

**Adaptive Data output (`indian_web_translation`)**: Adaptive Data changed 80 to 97% of references in every language. The strings cover the whole range of website text, from UI actions and errors to commerce and help pages.

| Rewrites per language | Themes in the prompts |
|---|---|
| ![Adapted completions changed by language](docs/screenshots/visualize-adaptive-changed.png) | ![Themes across prompts](docs/screenshots/visualize-adaptive-themes.png) |

Language balance in the sample: [DPO dataset](docs/screenshots/visualize-dpo-languages.png) | [Adaptive Data dataset](docs/screenshots/visualize-adaptive-languages.png)

### What we tried

![Training rounds on Adaption AutoScientist: code broken and quality per round](docs/screenshots/training-rounds.png)

| Run | Change | Result |
|---|---|---|
| SFT probe | 2k rows, 1 iteration | No better than base (code broken 2.5%, chrF 49.3) |
| DPO round 1 | 14k pairs, half synthetic negatives | Collapsed into repetition loops: 28.5% code broken. Pairs were too easy (loss 0.007, pair accuracy 1.0) |
| **DPO round 2 (released, `round2/`)** | 12.9k pairs, all on-policy negatives, `rpo_alpha` 1.0, beta 0.3 | No collapse. Learned brands and script, but alone it loses fluency (chrF 39.2) |
| DPO round 3 | Gentler (lr 2e-6, beta 0.5, length-normalised) | Over-learned the script reward and transliterated URLs: 20.8% code broken |
| **DPO round 4 (released, main)** | 12.7k pairs, same on-policy negatives, chosen = most fluent checked answer (397B, Adaptive Data or own best) | Fluency recovered: chrF 51.4 alone (round 2: 39.2), code broken 2.3% (round 2: 4.3%). Adaption win rate vs base 0.515 (rounds 1-2: 0.224) |
| **Best-of-6** | Base samples + round-2 adapter, picked by the checker | **0.2% code broken, chrF 50.4** |
| **Best-of-7** | Best-of-6 + round-4 adapter | **0.2% code broken, chrF 51.6, wrong script 1.1%** |

**Takeaway:** DPO with the model's own mistakes as negatives teaches the rules the checker measures. Whether the model stays fluent depends on the positives: human references alone (round 2) cost fluency, checked answers from a stronger model (round 4) bring it back. The checker that produced the training signal also works best as a filter at inference time. Details: [docs/MODEL_CARD.md](docs/MODEL_CARD.md). Papers used and full research notes: [docs/RESEARCH.md](docs/RESEARCH.md).

## Run it

```bash
# 1. Serve the model (GPU, e.g. one T4): base + both LoRAs with vLLM
#    <repo> = a download of huggingface.co/Nithin9585/BhashaPlug-4B (round 4 at the root, round 2 in round2/)
vllm serve Qwen/Qwen3.5-4B --enable-lora --max-lora-rank 16 \
  --lora-modules round4=<repo> round2=<repo>/round2 --port 8001

# 2. Translation server + demo shop at http://localhost:8000
pip install fastapi uvicorn openai sacrebleu
MODEL=Qwen/Qwen3.5-4B EXTRA_MODELS=round2,round4 BACKEND_URL=http://localhost:8001/v1 \
  uvicorn server.app:app --port 8000
```

Server settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `BACKEND_URL` | `http://localhost:8001/v1` | Any OpenAI-compatible endpoint (vLLM, llama.cpp, Ollama) |
| `MODEL` | `bhashaplug` | Main model name |
| `EXTRA_MODELS` | empty | More candidate models, comma-separated (for example the LoRA) |
| `N_SAMPLES` | `4` | Extra sampled candidates per string; `0` = greedy only |
| `CACHE_DB` | `server/cache.sqlite` | SQLite cache; each string is translated once per language |

If the backend is down, the server returns the English text and doesn't cache it, so the page never breaks.

## Repository layout

```
bhasha/                 core library, shared by training, evaluation, server and plug-in
  verify.py             the checker: code intact, brands kept, target script, no preamble, chrF++ (the RL reward)
  prompt.py             the single prompt used for every model
  select.py             checker-guided best-of-N picker (no reference needed)
  report.py             benchmark table for any results file
pipeline/               the research pipeline, in order (run from the repo root with python -m)
  data/                 1. human translations -> WebLoc-Bench
  rollouts/             2. base-model rollouts (GPU)
  adaption/             3. Adaptive Data and AutoScientist runs on the Adaption platform
  pairs/                4. DPO preference pairs (rounds 1, 2, 4)
  evaluate/             5. WebLoc-Bench evaluation: hosted models, adapters (GPU), best-of-N
notebooks/              the GPU steps as Colab notebooks and Kaggle kernels (they clone this repo)
data/                   pairs (train/test), rollouts, DPO pairs, Adaptive Data output, teacher outputs
results/                every system's WebLoc-Bench outputs, scored row by row
server/  plugin/  demo/ the product: translation server, one-line JS plug-in, demo shop
space-static/           the live Hugging Face Space (static); space/ is the Gradio version (needs a GPU backend)
docs/                   model card and screenshots
```

## Reproduce

Every step reads and writes files under `data/` and `results/`, and every intermediate file is included, so you can start at any step. Install: `pip install -r requirements.txt`. Steps on the Adaption platform need `ADAPTION_API_KEY` in `.env`.

| # | Step | Command | Output |
|---|---|---|---|
| 1 | Download human translations (WordPress, WooCommerce; GPL) | `python -m pipeline.data.download_po` | `data/raw/wp/*.po` |
| | Parse into pairs, drop pairs where the human broke code | `python -m pipeline.data.build_pairs` | `data/pairs/all.jsonl` |
| | Split by source sentence into train / WebLoc-Bench test | `python -m pipeline.data.split` | `data/pairs/{train,test}.jsonl` |
| 2 | Pick rollout prompts (16k train + 1.6k test) | `python -m pipeline.rollouts.make_rollout_set` | `data/rollouts/rollout_prompts.jsonl` |
| | Base-model rollouts, 4 samples per string (GPU) | [`notebooks/rollouts_colab.ipynb`](notebooks/rollouts_colab.ipynb) or [`notebooks/kaggle/rollouts`](notebooks/kaggle/rollouts) | `data/rollouts/rollouts_full.jsonl` |
| 3 | Adaptive Data on code-heavy references | `python -m pipeline.adaption.adaptive_data DATASET_ID` | `data/adaptive/adapted.jsonl` |
| 4 | Build DPO pairs (released adapter: round 2) | `python -m pipeline.pairs.build_dpo_r2` | `data/dpo/dpo_round2.jsonl` |
| | Train on AutoScientist (SFT then DPO, LoRA) | `HYPER='{"rpo_alpha":1.0,"dpo_beta":0.3,"learning_rate":5e-6}' python -m pipeline.adaption.launch_dpo data/dpo/dpo_round2.jsonl round2 2` | LoRA adapter |
| 5 | Baselines (hosted base 4B, 397B) | `python -m pipeline.evaluate.eval_hosted qwen3.5-397b` | `results/qwen3.5-397b.jsonl` |
| | Adapter alone on WebLoc-Bench (GPU; `ROUND=4` or `2`) | [`notebooks/evaluate_colab.ipynb`](notebooks/evaluate_colab.ipynb) or [`notebooks/kaggle/evaluate`](notebooks/kaggle/evaluate) | `results/bhashaplug-dpo{4,2}.jsonl` |
| | Test-set candidates for best-of-N (GPU) | [`notebooks/kaggle/test_samples`](notebooks/kaggle/test_samples) | `data/rollouts/test_samples4.jsonl` |
| | Best-of-6 system (round 2 only) | `python -m pipeline.evaluate.eval_bestofn results/bhashaplug-dpo2.jsonl` | `results/bestofn-plus.jsonl` |
| | Print any results table | `python -m bhasha.report results/bestofn-plus.jsonl` | |
| 6 | Round 4: 397B teacher on all training strings | `python -m pipeline.pairs.make_teacher_input` then `python -m pipeline.evaluate.eval_hosted qwen3.5-397b --in data/teacher/teacher_in_r4.jsonl --out data/teacher/teacher.jsonl` | `data/teacher/teacher.jsonl` |
| | Adaptive Data on the remaining training references | `python -m pipeline.adaption.adaptive_data_r4` | `data/adaptive/adapted_r4.jsonl` |
| | Build round-4 pairs | `python -m pipeline.pairs.build_dpo_r4` | `data/dpo/dpo_round4.jsonl` |
| | Train on AutoScientist | `HYPER='{"rpo_alpha":1.0,"dpo_beta":0.3,"learning_rate":5e-6}' python -m pipeline.adaption.launch_dpo data/dpo/dpo_round4.jsonl round4 2` | LoRA adapter |
| | Best-of-7 system (the shipped one) | `OUT=results/bestofn-r4.jsonl python -m pipeline.evaluate.eval_bestofn results/bhashaplug-dpo2.jsonl results/bhashaplug-dpo4.jsonl` | `results/bestofn-r4.jsonl` |

Checked: re-running the pair and best-of-N steps on the included files reproduces `data/dpo/dpo_round2.jsonl`, `data/dpo/dpo_round4.jsonl`, `results/bestofn-plus.jsonl` and `results/bestofn-r4.jsonl` byte for byte.

## Limits

- The training strings are WordPress/WooCommerce UI text. Long marketing copy and legal text are less tested.
- chrF++ measures similarity to one human translation, so a good translation worded differently scores lower.
- Translation is 8 languages, from English only.
- Best-of-7 costs about 7 generations per *new* string. The server cache makes repeat strings free.

## License

Code: Apache-2.0. Model: same as Qwen3.5-4B. Training data: GPL (WordPress translations).
