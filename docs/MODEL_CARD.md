---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
language: [en, hi, mr, bn, gu, ta, te, kn, ml]
tags: [translation, localization, indic, dpo, rlvr, lora, adaption]
pipeline_tag: translation
---

# BhashaPlug-4B

**Turn any Indian website into 8 Indian languages, and never break the website.**

[Live demo](https://huggingface.co/spaces/Nithin9585/BhashaPlug) | [Code, data and full benchmark](https://github.com/0xnithinmys/Bhashaplug-4B) | [Kaggle](https://www.kaggle.com/models/nithin958595/bhashaplug-4b)

## The problem, in simple words

Most Indian websites are in English, but most Indians are more comfortable in their own language. Website text is hard to translate because it hides **code**: `%s` is a slot the site fills with a number, `{name}` is filled with the customer's name, `<b>...</b>` makes text bold. If a translator changes any of these, the page shows garbage or breaks.

A real example from the test set, Tamil translation of `%s+ Million`:

| | Output | Result |
|---|---|---|
| Qwen3.5-4B before training | `%சுடர் மில்லியன்` | Broken: `%s` became `%சுடர்` ("flame"), so the number disappears |
| **BhashaPlug-4B** | `%s+ மில்லியன்` | Correct: shows "50+ மில்லியன்" |

## Why other tools fail

- **Google / Chrome page translate** works in each visitor's browser and cuts sentences at every tag, so Indian word order comes out jumbled, and the site owner can't fix anything.
- **Small AI models** translate the code too: the base 4B breaks code in **1.9%** of strings.
- **Huge AI models** (Qwen3.5-397B, 100 times bigger) still break code in **0.8%** of strings, cost money per call, and need your text sent to someone else's server.

## What BhashaPlug-4B does differently

1. **Breaks code in only 0.2% of strings**, 4 times less often than the 397B model.
2. **Broken output never reaches visitors:** a checker compares every translation with the English original, and anything that changed code is rejected (the English text stays).
3. **Keeps brand names** (Paytm, UPI, WooCommerce) and writes in the right script.
4. **Small and free to run:** 4B parameters on one GPU, on your own server. No data leaves it.
5. **Learned from its own mistakes:** it translated 16,000 real website sentences, an automatic checker scored every attempt, and DPO training (on Adaption AutoScientist) taught it to prefer its best checked attempts over its worst. No human labels and no AI judge.

Best for short website text: buttons, menus, product pages, form labels, error messages, help pages. It works on any website (WordPress, Shopify, plain HTML, React) through a one-line `<script>` plug-in, or through the translation server's API.

![WebLoc-Bench results](https://raw.githubusercontent.com/0xnithinmys/Bhashaplug-4B/main/docs/screenshots/results-chart.png)

## Technical summary

BhashaPlug-4B translates **website text** from English into 8 Indian languages: Hindi, Marathi, Bengali, Gujarati, Tamil, Telugu, Kannada and Malayalam. It does this **without breaking the code inside the text**: HTML tags, `{placeholders}`, `%s` / `%1$s`, URLs, entities and brand names come through unchanged.

It has two parts:

1. **LoRA adapters on Qwen3.5-4B**, trained with DPO on verifiable rewards on Adaption AutoScientist. An automatic checker scored the base model's own translations, and its worst ones became the "rejected" examples. The main adapter (repo root) is **round 4**; the earlier round-2 adapter is in `round2/`.
2. **Checker-guided best-of-N at inference.** Seven candidates go in: base greedy, 4 base samples and the greedy output of each adapter. The same checker picks one without a reference: code must be exact, brands kept, the target script used, and ties go to the candidate most similar to the others (MBR consensus).

This repo holds both adapters, the checker and picker code (`bhasha/`), and every benchmark output (`results/`).

## Results: WebLoc-Bench (1,600 held-out strings, 200 per language, 1,200 contain code)

| System | Code broken | chrF++ | Wrong script | Brand broken |
|---|---|---|---|---|
| Qwen3.5-4B (base) | 1.9% | 49.5 | 8.4% | 2.0% |
| Qwen3.5-397B (100 times larger) | 0.8% | **64.2** | 4.9% | 0.9% |
| Round-2 adapter alone (greedy) | 4.3% | 39.2 | 2.4% | 0.3% |
| Round-4 adapter alone (greedy) | 2.3% | 51.4 | 2.9% | 0.8% |
| Best-of-6 (round-2 adapter only) | 0.2% | 50.4 | 1.3% | 0.2% |
| **BhashaPlug-4B system (best-of-7)** | **0.2%** | 51.6 | **1.1%** | **0.2%** |

Lower is better for code broken, wrong script and brand broken. Higher is better for chrF++.

- **Code broken:** the share of strings with code in which any tag, placeholder, URL or entity was changed, dropped or invented.
- **Wrong script:** the share of outputs under 95% target-script letters.
- **Brand broken:** a glossary term such as WordPress or UPI was translated.
- **chrF++:** closeness to the human reference.

The 4B system breaks code **4 times less often than the 397B model** and **about 10 times less often than the base model**, and quality is above the base (51.6 vs 49.5). **Quality is still well below the 397B model.** The case for using it is safety and self-hosting, not top translation quality.

| Lang | bn | gu | hi | kn | ml | mr | ta | te |
|---|---|---|---|---|---|---|---|---|
| Code broken | 0.0% | 0.7% | 0.0% | 0.0% | 0.7% | 0.0% | 0.0% | 0.0% |
| chrF++ | 56.6 | 52.3 | 56.4 | 53.4 | 48.6 | 48.6 | 51.1 | 45.6 |

The same prompt (`bhasha/prompt.py`) and checker (`bhasha/verify.py`) were used for every system. To reproduce a table, run `python -m bhasha.report results/<file>.jsonl`.

## Quick start (vLLM: base model + both adapters, best-of-7)

```python
# pip install vllm sacrebleu ; download this repo; run from inside it so `bhasha` imports
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from bhasha.prompt import messages
from bhasha.select import pick

llm = LLM("Qwen/Qwen3.5-4B", dtype="float16", max_model_len=4096, enable_lora=True, max_lora_rank=16,
          limit_mm_per_prompt={"image": 0, "video": 0})
r4 = LoRARequest("round4", 1, ".")               # repo root: round-4 adapter
r2 = LoRARequest("round2", 2, "round2")          # round-2 adapter
kw = dict(chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)

src, lang = 'You have <b>%d items</b> in your <a href="/cart">cart</a>.', "hi"
msgs = [messages(src, lang)]
cands  = [o.text for o in llm.chat(msgs, SamplingParams(temperature=0, max_tokens=512), **kw)[0].outputs]
cands += [o.text for o in llm.chat(msgs, SamplingParams(n=4, temperature=0.8, top_p=0.95, max_tokens=512), **kw)[0].outputs]
for lora in (r2, r4):
    cands += [o.text for o in llm.chat(msgs, SamplingParams(temperature=0, max_tokens=512), lora_request=lora, **kw)[0].outputs]
print(pick(src, lang, cands))
```

For a website, put the translation server and the one-line JS plug-in in front of this (see the project repo). The server caches every sentence, so each string is translated only once, and the plug-in never shows a translation that changed code.

## Training

- **Data:** 96,208 human English-to-Indic website translations from WordPress core/admin and WooCommerce (translate.wordpress.org, GPL). About 1,300 pairs whose *human* translation broke code were removed by the checker. WebLoc-Bench is split from these by source sentence and was never trained on.
- **Rollouts:** the base model translated 16,000 training strings, 4 samples each (vLLM on T4).
- **Round-4 pairs (main adapter):** 12,683, balanced across languages.
  - **Rejected:** the model's own worst sample, so all rejected examples come from the model itself. 3,953 of them break a hard check.
  - **Chosen:** among the model's own best sample, the hosted Qwen3.5-397B translation and Adaption Adaptive Data rewrites, the one with the highest chrF++ against the human reference that passes every hard check: 397B 6,149, own sample 3,469, Adaptive Data 2,781, human reference as fallback 284.
  - Kept when the reward gap between chosen and rejected is at least 0.35.
- **Round-4 method:** Adaption AutoScientist `alignment`, 2 iterations. Best iteration: LoRA r16 / alpha 32 on all linear layers, lr 4e-6, 1 epoch, `dpo_beta` 0.4, `rpo_alpha` 0.2. Adaption win rate against the base model: 0.515 (round 2: 0.224).
- **Round-2 pairs (`round2/`):** 12,901, same rejected side; chosen was the model's own best sample if it passed every check with chrF at least 50 (4,373), otherwise the human reference (6,816) or an Adaptive Data rewrite (1,712). LoRA r16 / alpha 32, lr 5e-6, 2 epochs, `dpo_beta` 0.3, `rpo_alpha` 1.0.
- **Reward:** code tokens copied exactly (hard gate), brand glossary, target-script ratio, no preamble, chrF++ vs the reference. No LLM judge and no human labels.

### All rounds (failures kept for transparency)

![Training rounds](https://raw.githubusercontent.com/0xnithinmys/Bhashaplug-4B/main/docs/screenshots/training-rounds.png)

| Run | Change | Result |
|---|---|---|
| SFT probe | 2k rows, 1 iteration | No better than base (code broken 2.5%, chrF 49.3) |
| DPO round 1 | 14k pairs, half synthetic negatives, default settings | Collapsed into repetition loops: 28.5% code broken. Training showed the classic warning: chosen reward went negative and pair accuracy hit 1.0 early |
| DPO round 2 (`round2/`) | All-on-policy negatives, `rpo_alpha` 1.0 | No collapse; learned brands and script. But on its own it loses fluency (chrF 39.2) |
| DPO round 3 | Gentler (lr 2e-6, beta 0.5, length-normalised) | Over-learned the script reward: transliterated URLs letter by letter. 20.8% code broken |
| **DPO round 4 (main adapter)** | Same negatives, chosen = most fluent checked answer (397B, Adaptive Data or own best) | Fluency recovered: chrF 51.4 alone, code broken 2.3% |

**Takeaway:** DPO with the model's own mistakes as negatives teaches the rules the checker measures. Whether the model stays fluent depends on the positives: human references alone (round 2) cost fluency, checked answers from a stronger model (round 4) bring it back. The checker that produced the training signal also works best as a filter at inference time: the adapters add candidates that respect the rules, and the checker throws out the ones that break code.

## Intended use and limits

- **Intended use:** UI strings, product pages and help text for Indian websites and apps, self-hosted on one GPU (T4 class).
- **Limits:**
  - English source only.
  - Tested on short UI and help text from WordPress and WooCommerce.
  - chrF++ measures closeness to one human reference.
  - It can mistranslate rare terms; review legal and medical text.
  - Best-of-7 costs about 7 generations per *new* string. The server cache makes repeat strings free.

## Credits

Built for the Adaption *Adaptive Intelligence Challenge* (HackCulture), December 2026, using Adaption AutoScientist and Adaptive Data. Base model: Qwen3.5-4B (Apache-2.0). Training and test text: translate.wordpress.org (GPL-2.0-or-later). The `results/webloc_bench_test.jsonl` file is redistributed under the same terms.
