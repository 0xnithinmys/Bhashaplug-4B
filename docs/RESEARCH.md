# BhashaPlug-4B: research notes

This document lists the published research that BhashaPlug-4B builds on and the research work done in this project: the reward design, the benchmark, four training rounds (including the two that failed) and the findings.

All numbers come from the files in `results/` and can be recomputed with `python -m bhasha.report results/<file>.jsonl`.

## 1. Research question

Can a small open model (4B parameters) translate website text into Indian languages **without breaking the code inside it** (HTML tags, placeholders such as `%s` and `{name}`, URLs, entities, brand names), using only an automatic checker as the training signal: no human preference labels and no LLM judge?

Website strings are not plain prose. One changed character in a placeholder or tag breaks the page. General translation systems are not trained or checked for this. On our benchmark, even a 100 times larger model (Qwen3.5-397B) breaks code in 0.8% of strings.

## 2. Published research this project uses

We did not invent the training or decoding algorithms. The table shows which published method each part of the system uses and where it is in the code. DPO, RPO and LoRA run through Adaption AutoScientist; chrF++ comes from the `sacrebleu` library.

| Method | How BhashaPlug uses it | Where in the code | Paper |
|---|---|---|---|
| Direct Preference Optimization (DPO) | Trains the adapters on (chosen, rejected) translation pairs | `pipeline/pairs/build_dpo_r*.py`, `pipeline/adaption/launch_dpo.py` | Rafailov et al., 2023 [1] |
| DPO plus NLL loss on the chosen answer (`rpo_alpha`) | Keeps the model close to good outputs; stopped the round-1 collapse | `rpo_alpha` in `pipeline/adaption/launch_dpo.py` | Pang et al., 2024 [2] |
| Preference pairs from the model's own samples, checked for correctness | Rejected = the model's own worst sample; chosen = a sample that passes every check | `pipeline/rollouts/`, `pipeline/pairs/build_dpo_r2.py`, `build_dpo_r4.py` | Pang et al., 2024 [2]; Tajwar et al., 2024 [3] |
| Rewards that a program can verify | The checker in `bhasha/verify.py` scores every translation with fixed rules; used to build pairs offline, not for online RL | `bhasha/verify.py` | Lambert et al., 2024 (Tulu 3, "RLVR") [4] |
| Low-Rank Adaptation (LoRA) | All adapters are LoRA, rank 16, alpha 32, on all linear layers | AutoScientist settings, `docs/MODEL_CARD.md` | Hu et al., 2021 [5] |
| Learning from a larger model's outputs | Round 4 takes most chosen answers from checked Qwen3.5-397B translations | `pipeline/pairs/build_dpo_r4.py`, `data/teacher/` | Kim and Rush, 2016 (sequence-level distillation) [6] |
| Best-of-N with a verifier | Generate 7 candidates, keep the one the checker scores highest | `bhasha/select.py`, `pipeline/evaluate/eval_bestofn.py` | Cobbe et al., 2021 [7] |
| Minimum Bayes Risk (MBR) selection | Ties between candidates go to the one most similar to the others (average chrF++) | `bhasha/select.py` | Kumar and Byrne, 2004 [8] |
| chrF and chrF++ | Quality metric and the fluency part of the reward | `bhasha/verify.py` (`CHRF(word_order=2)`) | Popovic, 2015 [9]; Popovic, 2017 [10] |
| sacreBLEU | Standard implementation of chrF++ | `bhasha/verify.py`, `bhasha/select.py` | Post, 2018 [11] |
| Reward over-optimization | Explains the round-3 failure: the model gamed the script reward | Section 5 | Gao, Schulman and Hilton, 2023 [12] |
| vLLM (PagedAttention) | Fast sampling for rollouts and evaluation, and the serving backend | `pipeline/rollouts/rollout_gpu.py`, `pipeline/evaluate/eval_adapter_gpu.py`, `server/` | Kwon et al., 2023 [13] |

Base model: [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0). Teacher and comparison model: Qwen3.5-397B, hosted on Adaption.

## 3. What this project adds

1. **A code-safety checker used as the reward** (`bhasha/verify.py`). Five parts, all automatic:
   - every HTML tag, placeholder, URL and entity must be copied exactly (hard gate);
   - brand terms from a glossary must be kept;
   - the output must be in the target script (script ratio);
   - no chatty preamble ("Here is the translation...");
   - chrF++ against the human reference (training only).
2. **WebLoc-Bench**, a held-out benchmark for website translation into 8 Indian languages (Section 4).
3. **Pair design that separates rules from fluency.** The rejected side is always the model's own real mistake (on-policy). The chosen side is the most fluent candidate that passes every hard check, chosen from several sources. Section 5 shows that the source of the chosen answers decides whether the model stays fluent.
4. **The same checker at training and at inference time.** The checker that builds the training pairs also picks the best of 7 candidates at run time, without a reference. If every candidate breaks code, the server and the JavaScript plug-in show the English original, so a broken translation never reaches the page.
5. **A documented set of four DPO rounds**, with the two failed rounds kept and explained (Section 5).

## 4. Benchmark: WebLoc-Bench

- **Source:** real human translations of website strings from translate.wordpress.org (WordPress core, WordPress admin, WooCommerce; GPL). 99,332 translations were downloaded with `pipeline/data/download_po.py`.
- **Test set:** 1,600 strings, 200 per language (Hindi, Marathi, Bengali, Gujarati, Tamil, Telugu, Kannada, Malayalam). 1,200 of them contain code. By project: WordPress core 809, admin 549, WooCommerce 242.
- **No leakage:** the test set is split from training by source sentence, so no English test sentence appears in training. Round-4 pairs were checked: 0 overlap by id and by source.
- **Data finding:** about 1,300 *human* reference translations broke code themselves (a lost tag or placeholder). They were removed. Human references are not automatically safe for code, which is why the code check is a hard gate and not something learned from references.
- **Metrics:** code broken (%), wrong script (%), brand broken (%), and chrF++ against the human reference. The same prompt and the same checker are used for every system.

File: `data/pairs/test.jsonl` in this repository (the same 1,600 rows are `results/webloc_bench_test.jsonl` in the Hugging Face model repo).

## 5. Experiments: four DPO rounds on Adaption AutoScientist

All runs: Qwen3.5-4B with LoRA, trained on Adaption AutoScientist. The base model first translated 16,000 training strings, 4 samples each (vLLM), to collect its own mistakes.

| Run | What changed | Code broken | chrF++ | Outcome |
|---|---|---|---|---|
| Qwen3.5-4B base | none | 1.9% | 49.5 | baseline |
| SFT probe | 2k rows, 1 iteration | 2.5% | 49.3 | no better than base |
| DPO round 1 | 14k pairs, half synthetic negatives, default settings | 28.5% | 26.8 | collapsed into repetition loops |
| DPO round 2 | 12.9k pairs, all negatives from the model itself, `rpo_alpha` 1.0, beta 0.3 | 4.3% | 39.2 | learned brands and script, lost fluency |
| DPO round 3 | same pairs, gentler (lr 2e-6, beta 0.5, length-normalised) | 20.8% | 32.4 | over-optimized the script reward |
| **DPO round 4** | 12.7k pairs, chosen = most fluent checked answer (397B, Adaptive Data or own best) | 2.3% | 51.4 | fluency recovered |
| Best-of-6 | base samples + round-2 adapter, checker picks | 0.2% | 50.4 | |
| **Best-of-7 (shipped)** | best-of-6 + round-4 adapter | **0.2%** | **51.6** | wrong script 1.1%, brand broken 0.2% |
| Qwen3.5-397B (reference point) | 100 times larger, hosted | 0.8% | 64.2 | |

### What each failure taught us

- **Round 1: easy negatives cause collapse.** Half the rejected answers were synthetic corruptions (for example, a deleted tag). The model separated them almost perfectly (loss 0.007, pair accuracy 1.0) and learned nothing useful; the chosen reward went negative and the model fell into repetition loops. Fix: use only the model's own real mistakes as negatives, and add the NLL term on chosen answers (`rpo_alpha`) [2].
- **Round 2: rules learned, fluency lost.** With real negatives the collapse stopped, and wrong script fell to 2.4% and brand broken to 0.3%. But most chosen answers were human references, which are stylistically far from the model's own outputs, and chrF++ fell to 39.2.
- **Round 3: reward over-optimization.** A gentler setting with length normalisation over-learned the script reward: the model transliterated URLs and Latin text letter by letter into Indian scripts, which breaks code (20.8%). This is the proxy-reward over-optimization described by Gao et al. [12].
- **Round 4: the chosen side decides fluency.** Keeping the same real negatives but taking the chosen answer from the most fluent *checked* candidate (Qwen3.5-397B 6,149, own sample 3,469, Adaptive Data 2,781, human reference 284; 12,683 pairs, reward gap at least 0.35) recovered fluency: chrF++ 51.4 alone, above the base model.

### Other observations

- **Adaption's win rate was an early warning.** AutoScientist reports a win rate against the base model after training. It was 0.224 for rounds 1 and 2 and 0.515 for round 4. A low win rate came before a regression in our own evaluation, so we checked it before spending GPU time on a full evaluation.
- **Training logs.** The healthy rounds (2 and 4) kept a positive chosen reward and pair accuracy rising gradually (round 2: 0.61 to 0.85). Round 1 showed the warning signs early: negative chosen reward and pair accuracy at 1.0.
- **The checker helps most at inference.** On their own, the adapters still break code (2.3% for round 4). As candidates in best-of-7 they add outputs that follow the rules, and the checker drops the broken ones: 0.2% code broken, 4 times less than the 397B model and about 10 times less than the base model.

### Per-language results (best-of-7)

| Lang | bn | gu | hi | kn | ml | mr | ta | te |
|---|---|---|---|---|---|---|---|---|
| Code broken | 0.0% | 0.7% | 0.0% | 0.0% | 0.7% | 0.0% | 0.0% | 0.0% |
| chrF++ | 56.6 | 52.3 | 56.4 | 53.4 | 48.6 | 48.6 | 51.1 | 45.6 |

## 6. Adaption platform work

- **AutoScientist:** an SFT probe and all 4 DPO rounds (LoRA on Qwen3.5-4B).
- **Adaptive Data:** rewrote 4,793 code-heavy references (4,367 passed every hard check and were used), then 12,400 more training references for round 4. Only rewrites that pass the checker were used. No test-set rows were sent.
- **Hosted Qwen3.5-397B:** translated all 16,000 training strings as a teacher (code broken 0.7%, chrF++ 64.5 on train). Its checked outputs were the main source of round-4 chosen answers. It is also the large-model comparison on the benchmark.
- **Visualize:** used to check the DPO dataset. Chosen answers never lose a tag or placeholder; rejected answers lose HTML tags in 14% of eligible rows.

## 7. Limits

- Translation quality (chrF++ 51.6) is still well below Qwen3.5-397B (64.2). The case for this model is code safety, small size and self-hosting, not top translation quality.
- chrF++ compares with one human reference, so a correct translation worded differently scores lower.
- Tested on short UI and help text from WordPress and WooCommerce; long marketing and legal text are less tested.
- English source only. Best-of-7 costs about 7 generations per new string; the server cache makes repeated strings free.

## 8. References

1. Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023. https://arxiv.org/abs/2305.18290
2. Richard Yuanzhe Pang, Weizhe Yuan, Kyunghyun Cho, He He, Sainbayar Sukhbaatar, Jason Weston. *Iterative Reasoning Preference Optimization.* NeurIPS 2024. https://arxiv.org/abs/2404.19733
3. Fahim Tajwar, Anikait Singh, Archit Sharma, Rafael Rafailov, Jeff Schneider, Tengyang Xie, Stefano Ermon, Chelsea Finn, Aviral Kumar. *Preference Fine-Tuning of LLMs Should Leverage Suboptimal, On-Policy Data.* ICML 2024. https://arxiv.org/abs/2404.14367
4. Nathan Lambert et al. *Tulu 3: Pushing Frontiers in Open Language Model Post-Training.* 2024. https://arxiv.org/abs/2411.15124
5. Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. https://arxiv.org/abs/2106.09685
6. Yoon Kim, Alexander M. Rush. *Sequence-Level Knowledge Distillation.* EMNLP 2016. https://arxiv.org/abs/1606.07947
7. Karl Cobbe et al. *Training Verifiers to Solve Math Word Problems.* 2021. https://arxiv.org/abs/2110.14168
8. Shankar Kumar, William Byrne. *Minimum Bayes-Risk Decoding for Statistical Machine Translation.* HLT-NAACL 2004. https://aclanthology.org/N04-1022/
9. Maja Popovic. *chrF: character n-gram F-score for automatic MT evaluation.* WMT 2015. https://aclanthology.org/W15-3049/
10. Maja Popovic. *chrF++: words helping character n-grams.* WMT 2017. https://aclanthology.org/W17-4770/
11. Matt Post. *A Call for Clarity in Reporting BLEU Scores.* WMT 2018. https://aclanthology.org/W18-6319/
12. Leo Gao, John Schulman, Jacob Hilton. *Scaling Laws for Reward Model Overoptimization.* ICML 2023. https://arxiv.org/abs/2210.10760
13. Woosuk Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023. https://arxiv.org/abs/2309.06180

Data: translate.wordpress.org (GPL-2.0-or-later). Platform: Adaption AutoScientist, Adaptive Data and Visualize.
