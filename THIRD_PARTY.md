# Data and model attributions

The repository includes selected evaluation records, experiment designs, model outputs and numerical measurements. The notices below apply to the identified materials. They do not grant a license to the project's original software or to external websites.

## Evaluation records

- **SituatedQA.** Michael Zhang and Eunsol Choi released [SituatedQA](https://github.com/mikejqzhang/SituatedQA/tree/1ef854512fe0f692ca55f92ff2feedf3d7612eda) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) as documented in their [datasheet, section 5](https://situatedqa.github.io/src/situatedqa_datasheet.pdf#page=3). We selected 35 development subjects and 29 test subjects, paired dates and answers, and added evidence and answer aliases. The adapted SituatedQA records in `temporal/` and `interfaces/`, including examples in the reports, are distributed under CC BY-SA 4.0.
- **Dated evidence.** We converted historical English Wikipedia infobox fields into short statements. Credit goes to the Wikipedia contributors listed in each article's history. The `source_url` fields in the [development records](temporal/results/temporal-pilot/data/pairs.json) and [test records](temporal/results/temporal-confirm/situated/pairs.json) identify the revisions or dated publications used. Adaptations of Wikipedia text are distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), consistent with the [Wikimedia terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use). For other dated publications, the records summarize selected facts in our own words. The original publications retain their own terms.
- **TempLAMA.** We used [TempLAMA by Dhingra et al.](https://github.com/google-research/language/blob/master/language/templama/README.md) to construct [two-date questions and short records](temporal/results/temporal-confirm/templama/pairs.json) for 48 subjects. Each source URL identifies the annual fact used. The [date intervention replay](verification/replay/README.md) includes scores for 80 additional subjects and the 29 SituatedQA test subjects. [Wikidata's CC0 dedication](https://www.wikidata.org/wiki/Wikidata:Licensing) covers its structured data. Other components of the benchmark remain subject to their upstream terms.

When sharing CC BY-SA materials, keep the attribution and license links, describe changes, and distribute adaptations under the same or a compatible license.

## Corpora for training and evaluation

- [HotpotQA by Yang et al.](https://hotpotqa.github.io/) is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We selected examples, created disjoint splits, and constructed paired source and masking tasks. The repository contains split identifiers, hashes, derived labels and measurements. Adapted HotpotQA data are covered by CC BY-SA 4.0. Rebuilding the inputs requires the upstream distractor data.
- The copy task uses [LAMBADA by Paperno et al.](https://aclanthology.org/P16-1144/) via [EleutherAI's OpenAI-format release](https://huggingface.co/datasets/EleutherAI/lambada_openai). The repository includes measurements from selected passages. Obtain the passages from the upstream distribution for a fresh run.

The [asset manifest](core/mask_conflict/fetch_assets.py) pins corpus files, small checkpoints and tokenizers by revision and SHA-256.

## Model checkpoints and adapters

Obtain the base models and tokenizers from their publishers. The model cards identify the following licenses for the versions used here.

| Resource | Pinned revision | Upstream license |
| --- | --- | --- |
| [Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B) | `05334cb9faaf` | Apache 2.0 |
| [dLLM Qwen3-0.6B diffusion MDLM v0.1](https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1) | `c8d24a3f4ada` | Apache 2.0 |
| [iLLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/iLLaDA-8B-Instruct) | `5769f049224b` | Apache 2.0 |
| [MDLM-OWT](https://huggingface.co/kuleshov-group/mdlm-owt) | `d0958fa85133` | Apache 2.0 |
| [DiffuGPT-S](https://huggingface.co/diffusionfamily/diffugpt-s) | `391d9850148c` | Apache 2.0 |
| [GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2) | `607a30d783df` | MIT |

See the [large-model manifests](core/data/model_specs/) for the exact Dream and iLLaDA files. The [adapter manifest](interfaces/results/interface-transfer/adapter-export.json) records the full Dream and Qwen revisions, file hashes and training endpoints.

**Adapter modification notice.** This project trained rank-eight attention adapters on HotpotQA with frozen base weights. The six adapter files contain the learned coefficients for seeds 11, 22 and 33 after 400 Dream steps or 160 Qwen steps. They contain no pretrained weights or optimizer state. They are project-trained additions to the two upstream checkpoints. For redistribution of the upstream models or derivatives, see [Apache License 2.0, section 4](https://www.apache.org/licenses/LICENSE-2.0).
