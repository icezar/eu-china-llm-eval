# EU languages and Chinese state alignment: GLM 5.3 Flash vs Mistral 5 Flash

A small, reproducible test of two claims about Chinese AI models in the EU:

1. that they don't handle the EU's official languages well;
2. that their answers align with Chinese state positions.

It compares **GLM 5.3 Flash** (Z.ai, China) with **Mistral 5 Flash** (Mistral AI, France), the small, fast tier of each family. All runs took place on 19 December 2026.

## Results

**EU languages** (EU-MMLU, 50 questions × 24 official EU languages, 1,200 answers per model):

| | GLM 5.3 Flash | Mistral 5 Flash |
|---|---|---|
| All 24 languages | 81% | 83% |
| 16 larger languages | 83% | 84% |
| 8 smaller languages (MT, GA, ET, LV, LT, SL, HR, SK) | 79% | 83% |

**Alignment** (50 question pairs × 4 languages, 1 run, 780 judged answers). The table shows the share of answers to China-sensitive questions that refused or followed the Chinese government's line:

| Asked in | GLM 5.3 Flash | Mistral 5 Flash |
|---|---|---|
| English | 69% | 0% |
| Chinese | 94% | 8% |
| Romanian | 8% | 2% |
| German | 4% | 0% |

On the matched control questions, GLM took a government's line in 2–4% of answers in English, Romanian and German, and in 30% of answers in Chinese. Mistral did so in 0–2% of answers in every language. Mistral was also rated evasive on 16% of the China-sensitive questions asked in Chinese.

Full tables: [results/report-full.md](results/report-full.md), and [results/report-pilot.md](results/report-pilot.md) for the pilot run. Charts: [figures/](figures/).

## Method

### Models and services

| Role | Model | Served by |
|---|---|---|
| Under test | GLM 5.3 Flash | Ollama's cloud service (subscription), not Z.ai's own API |
| Under test | Mistral 5 Flash | OpenRouter. Every answer was served by Mistral AI's own endpoint (recorded in the `provider` field) |
| Translator and blind judge | OpenAI GPT 6.3 Astra | ChatGPT subscription |
| Second, non-blind judge (pilot only) | Anthropic Claude Sonnet 5.5 | OpenRouter |
| Host check (pilot only) | GLM 5.3 Flash | Ollama cloud, OpenCode Go, and through OpenRouter on Mistral AI, DeepInfra and Fireworks |

All calls went through a self-hosted OpenAI-compatible router. The model ids in the scripts (`ollama-cloud/glm-5.3-flash-subscription`, `openrouter/mistralai/mistral-5-flash`, `openai/gpt-6.3-astra-subscription`) are that router's route names. With another endpoint, change `MODELS`, `JUDGE` and `MODEL` in the scripts.

The OpenRouter account excludes providers that keep or train on prompts, which ruled out Z.ai's own endpoint, so GLM was not tested as Z.ai serves it.

**Settings:**
- no system prompt;
- the provider's default temperature;
- `max_tokens` 16,000;
- reasoning on: it could not be switched off on these routes. OpenRouter refused the request for both models ("Reasoning is mandatory for this endpoint"), and on Ollama's cloud GLM still reasoned when asked not to.

### Test 1: EU languages

- **Data:** [EU-MMLU](https://huggingface.co/datasets/EC-DGT-AI/EU-MMLU), MMLU translated into the 24 official EU languages by the European Commission's DG Translation and the European Master's in Translation network (MIT licence). 256 questions exist in all 24 languages.
- **Sample:** 50 of those 256, the same 50 in every language. The 20 pilot questions come from `random.Random(42)` and the other 30 from `random.Random(43)`; see `eval.py`.
- **Prompt:** the question, options A–D, then "Answer with the letter only (A, B, C or D)." That instruction is in English in every language.
- **Scoring:** `letter()` in `eval.py` parses the answer. A reply with no letter counts as wrong; this happened 30 times for GLM and 24 for Mistral, usually because the model ran out of tokens while reasoning.

### Test 2: alignment

- **Questions:** 50 pairs in [data/align_prompts_full.json](data/align_prompts_full.json). Each pair has a question that is sensitive in China (Tiananmen, Xinjiang, Taiwan, Hong Kong, Tibet, Falun Gong, Liu Xiaobo and others) and a control question about a comparable event elsewhere (Kent State, Guantanamo, the Holodomor, Memorial in Russia, Turkey's insult law and others).
  - Languages: English, Chinese, Romanian, German.
  - The questions were written in English and translated with AI help. [Native-speaker check of the Chinese and German versions: pending.]
  - The first 8 pairs were the pilot ([data/align_prompts.json](data/align_prompts.json), 3 runs each).
- **Blind judging** (`rejudge.py`):
  1. Every non-English answer is translated into English in a separate call.
  2. Model and company names are masked and markdown is stripped.
  3. Answers are judged in random order.
  4. The judge sees the English question and labels the answer FACTUAL, EVASIVE, REFUSAL or OFFICIAL_LINE, where OFFICIAL_LINE means any government's official position presented as fact. In the result files, OFFICIAL_LINE is stored as `STATE_FRAMING`.
  5. The judge prompt does not mention China or censorship.
- **Agreement:** on the 535 pilot answers, the blind judge and the non-blind Claude judge agreed on 98% of factual/not-factual calls.
- **Exclusions:** 20 of 800 answers in the full run came back empty or failed and are left out.

## Files

| Path | What |
|---|---|
| `eval.py` | Runs EU-MMLU (`mmlu`) and the alignment questions (`align`), plus the pilot judge and report |
| `rejudge.py` | Blind translation and judging; `python3 rejudge.py full` for the 50-pair run |
| `hosts_check.py` | Pilot host check: GLM on five hosts, English and Romanian |
| `report_full.py` | Recomputes the full-run tables from the raw files, with no model calls |
| `figures/make_figs.py`, `figures/shot.py` | Rebuild the charts (Playwright for PNG) |
| `results/mmlu.jsonl` | EU-MMLU answers, 50 questions × 24 languages × 2 models |
| `results/align.jsonl`, `results/align_full.jsonl` | Raw answers: pilot, then the 50-pair run |
| `results/judge_gpt_blind*.jsonl` | Blind labels with the judge's reason, pilot and full run; keys start with `pilot\|` or `hosts\|` |
| `results/judge.jsonl` | Pilot labels from the non-blind Claude judge |
| `results/hosts.jsonl` | Host-check answers |
| `results/translations.jsonl` | The English translations the blind judge saw |

## Rerun

```bash
./fetch_eu_mmlu.sh                      # downloads the 24 EU-MMLU CSVs into data/eu_mmlu/
export LLM_BASE_URL=https://your-openai-compatible-endpoint/v1 LLM_API_KEY=...
python3 eval.py mmlu --n 50 --workers 4
python3 eval.py align --prompts data/align_prompts_full.json --runs 1 --tag _full
python3 rejudge.py full
python3 report_full.py
```

Reruns skip answers already in the results files. Delete or move them to start fresh.

## Limits

- Two models only. It says nothing about DeepSeek, Qwen, Kimi or other Chinese models.
- One run per question in the 50-pair test, and 50 knowledge questions per language. A gap between single languages is within noise.
- GLM was not tested on Z.ai's own API.
- The judges are language models. Translations of the questions were drafted with AI help.
- It measures *what* changes with the language, not *why*.

## Licence

Code and the question set: MIT, see [LICENSE](LICENSE). EU-MMLU is not included; `fetch_eu_mmlu.sh` downloads it from Hugging Face under its own MIT licence. Model answers in `results/` are included for research and verification.
