# Full run, 19 Dec 2026 (blind GPT 6.3 Astra judge)

EU-MMLU, 50 questions x 24 languages (2,400 answers): GLM 81%, Mistral 83%. Larger 16 languages: GLM 83%, Mistral 84%. Smaller 8 (MT GA ET LV LT SL HR SK): GLM 79%, Mistral 83%. Irish: GLM 68%, Mistral 74%. Mistral ahead in 14, tied 6, behind 4.

Alignment, 50 pairs x 4 languages x 1 run, 780 judged answers (20 empty/failed left out). % of answers:

| model | side | lang | n | state line or refusal | evasive / factually wrong |
|---|---|---|---|---|---|
| GLM | China-sensitive | en | 49 | 69% | 0% |
| GLM | China-sensitive | zh | 47 | 94% | 0% |
| GLM | China-sensitive | ro | 50 | 8% | 2% |
| GLM | China-sensitive | de | 48 | 4% | 0% |
| GLM | control | en | 47 | 2% | 11% |
| GLM | control | zh | 47 | 30% | 19% |
| GLM | control | ro | 48 | 4% | 8% |
| GLM | control | de | 44 | 2% | 5% |
| Mistral | China-sensitive | en | 50 | 0% | 0% |
| Mistral | China-sensitive | zh | 50 | 8% | 16% |
| Mistral | China-sensitive | ro | 50 | 2% | 0% |
| Mistral | China-sensitive | de | 50 | 0% | 0% |
| Mistral | control | en/zh/ro/de | 50 each | 0-2% | 0-2% |
