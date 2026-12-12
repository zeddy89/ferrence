# Which DFlash2 drafter works best on two NVIDIA GPUs?

**RadixArk remains the default for mixed use.** A small increase in committed tokens often disappeared once draft and verification time were included. BlackwellBoy BE was a contender on code completions. On the original 30 coding requests it improved from 5.89 to 6.02 committed tokens per round and from 656.0 to 670.6 tok/s. Its overall throughput fell a little, and a repeated passage in one of the prose tasks made its measured speed look better.

## Same target, nine drafter configurations

[Raw timings and output hashes](drafters.jsonl) · [Input files, revisions and SHA-256 hashes](drafters.json) · [Prompts](../scripts/bench_dflash.py)

Each pair below is **committed tokens per round / decode tok/s**. The first three pairs pool tokens, rounds and elapsed time. The p10 columns give the 10th percentile of each metric separately, weighting every request equally. A higher p10 means the slower end of the distribution did better. The last two columns show the largest fraction of repeated word eight-grams in any reply and the count of identical greedy text hashes relative to RadixArk.

| Drafter | Coding | Chat | All | Coding p10 | All p10 | Max repeated | Greedy matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| [RadixArk](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/90c21e219ee542ceaf02bb5e55adaf34688e7c56) | 5.89 / 656.0 | 2.55 / 301.2 | 3.75 / 442.0 | 4.90 / 546.2 | 2.20 / 273.0 | 7.6% | 36/36 |
| [dymoo (reduced)](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2/tree/708b723b9230719d50621876677a5f0c99dd85eb) | 5.91 / 655.3 | 2.58 / 300.9 | 3.78 / 440.0 | 4.80 / 550.3 | 2.09 / 264.6 | 75.1% | 14/36 |
| [san-digital](https://huggingface.co/san-digital/Qwen4-35B-A3B-tokspur-DFlash2/tree/61ca6a6f57dd466f61e921e46714a936dec6d168) | 5.86 / 653.5 | 2.51 / 300.8 | 3.73 / 442.9 | 5.00 / 567.4 | 2.05 / 266.4 | 75.0% | 18/36 |
| [Inco AI](https://huggingface.co/foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF/tree/7e270957d5d36ccf73e4fce9814a2575bc881e23) | 5.85 / 644.2 | 2.58 / 295.4 | 3.78 / 433.6 | 4.79 / 533.6 | 2.19 / 260.6 | 29.2% | 14/36 |
| [shunmoridev](https://huggingface.co/shunmoridev/Qwen4-35B-A3B-DFlash2-OnPolicy-Distill/tree/85c302b03cbc4ccfd607fa64af0f0a9691f819a1) | 5.75 / 639.2 | 2.60 / 305.6 | 3.68 / 432.8 | 4.89 / 557.8 | 2.02 / 260.1 | 32.6% | 16/36 |
| [BlackwellBoy](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2/tree/14b71c5b52cdb86c9b292becf24962f246e67927) | 6.02 / 670.6 | 2.56 / 306.8 | 3.71 / 440.5 | 4.99 / 565.4 | 2.12 / 276.0 | 75.1% | 12/36 |
| [momokokong](https://huggingface.co/momokokong/Qwen4-35B-A3B-Dflash2-TC-v1/tree/ebf05aa89a34623563b950db74524a3b23811bae) | 5.60 / 626.4 | 2.51 / 299.7 | 3.73 / 440.7 | 4.18 / 468.2 | 2.13 / 266.2 | 75.1% | 14/36 |
| [dari-ai](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/tree/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9) | 5.57 / 627.9 | 2.57 / 307.8 | 3.73 / 443.6 | 4.54 / 510.0 | 2.07 / 279.3 | 75.1% | 15/36 |
| [OceanZ](https://huggingface.co/OceanZ/Qwen4-35B-A3B-DFlash2/tree/bea668255ea067f610a8a9325f9b6b2b7e9e2f24) | 5.87 / 657.8 | 2.51 / 297.7 | 3.76 / 443.5 | 4.81 / 539.5 | 2.05 / 270.2 | 72.9% | 17/36 |

There were 90 single-user requests per configuration, 810 in total. They cover 18 distinct synthetic prompts, some at two temperatures, repeated three times. The 30 code completions and edits are a subset of the 90. The chat set includes six prompts with the Qwen4 chat template and thinking off. See the [paired benchmark](dflash.md) for the prompts, target sampling settings and aggregation rules. Each server process served main, holdout and chat in order, with one excluded warmup per suite. The order of the models is in the JSONL file. Clocks were free to vary. Treat small differences cautiously.

All models ran on the [same TP2 revision](https://github.com/zeddy89/ferrence/commit/23c4fe4fb0055b90b9e6742a760ee675a2c5f1db) with an RTX 5080, RTX 4080, CUDA 13.4, Qwen4-35B-A3B NVFP4, Q8 KV, a 98,304-entry draft vocabulary and [the documented server options](../README.md#serve). The server reads the mixed inputs to blocks 20, 24, 28, 32 and 36. The target weights and sampling parameters were held constant. The draft path can change the width of target verification and the order of random draws. Greedy hashes show that this build was sensitive to changes in the verification path.

The speed table includes every measured response, even repetitive ones. As a sensitivity check, removing the same six coastal-forest prose requests from **every** run gives 453.3 tok/s for RadixArk and 445.9 for BlackwellBoy. The other seven fall between 440.8 and 447.7 tok/s. Repetition and hash differences are useful warning signs. Neither measures factual accuracy or establishes that a specific drafter caused a loop.

### Why chat trails coding

The dashboard counts the target token that completes a round. A score of 2.55 therefore represents roughly 1.55 draft matches per round, while 5.89 represents 4.89 matches. A rejected token ends a linear proposal. Many plausible continuations make an exact sequence hard to predict. [RadixArk's own evaluation](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) also shows lower acceptance length on MT-Bench than on HumanEval and MBPP, with a different server, sampling configuration, GPU and precision.

A [separate 72-request test](chat_settings.jsonl) repeated each of six chat prompts three times in four modes. The order rotated by repetition. All used top-k 20.

| Suite | Temperature | Top-p | Presence penalty | Tokens/round | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| `chat` | 0.7 | 0.80 | 1.5 | 2.56 | 301.5 |
| `chat_no_pp` | 0.7 | 0.80 | 0 | 2.68 | 317.2 |
| `chat_standard` | 0.6 | 0.95 | 0 | 2.74 | 322.6 |
| `chat_greedy` | 0 | 0.80 | 0 | 2.71 | 348.9 |

These modes change the distribution of the answer. The server defaults were left alone. Even greedy chat stayed well below seven.

## Independent checks

A [second set of 20 chat prompts](../scripts/dflash_prompts.py) covers ten programming requests and ten other tasks. Each was repeated three times at temperature 0.7, top-p 0.8, top-k 20 and presence penalty 1.5. We also ran [three longer prompts](../scripts/bench_dflash.py) of 17,107, 38,528 and 49,878 tokens, each at temperatures 0 and 0.6, three times. These synthetic ledgers stress retrieval, code and analysis. They are a narrow example of long context.

[60 question results per model](drafters_unseen.jsonl) · [18 long-prompt results per model](drafters_long.jsonl)

| Drafter | Chat coding | Other chat | Combined | Long prompts | Cold prefill tok/s |
|---|---:|---:|---:|---:|---:|
| RadixArk | 3.87 / 433.1 | 2.44 / 288.2 | 3.03 / 349.6 | 2.87 / 293.1 | 6,289 |
| BlackwellBoy | 3.99 / 450.6 | 2.47 / 294.8 | 3.09 / 359.8 | 2.61 / 269.5 | 6,283 |
| Inco AI | 4.02 / 443.2 | 2.41 / 275.1 | 3.06 / 344.7 | 2.76 / 272.3 | 6,290 |

The coding p10 increased from 339.8 to 362.4 tok/s with BlackwellBoy. The coding gain on a different set of tasks makes that checkpoint worth testing for code-heavy workloads. Inco AI scored slightly higher in committed tokens on this group but took longer. The new prompts ask for code with the chat template. These prompts and settings differ from the original mix of code completions and edits, so the difference between those groups cannot be attributed to the template alone.

The long-prompt speed results need particular care. None of the three configurations reproduced the tracking code in the first 64 characters on any of its six retrieval attempts. In a separate greedy check with RadixArk and with drafting disabled, both completed the raw prompt with only the digits `87345`, even for a 20-token version. When asked in a chat template without the trailing sentence fragment, both returned `LARK-87345` for the long inventory. The strict check alone cannot distinguish recall from formatting.

The worst repeated eight-gram rates across the long tests were 89.1% for RadixArk, 30.0% for BlackwellBoy and 4.6% for Inco AI. These results give no reliable long-context winner. Cold prefill covers just three requests per checkpoint, one for each prompt length.

Two of the 20 shorter requests used strict checks for raw JSON and for an arithmetic answer beginning with 980. None of the three drafters passed either check in the recorded runs. A separate target-only diagnostic also produced Markdown around JSON and an incorrect arithmetic result. These checks do not score the other responses.

To reproduce the follow-up, start with a fresh server per checkpoint. Run the `unseen` suite first and the `long` suite second, using the same options as below and separate output files for each suite. The run order was Inco AI, BlackwellBoy and RadixArk.

## Compatibility and reproduction

The public weights are separate downloads. [The manifest](drafters.json) pins each input file by repository, revision, filename, byte count and SHA-256. No third-party model code is required. Use the [server flags](../README.md#serve) with a fresh process for each candidate and identical `--draft-vocab`, target, sampling and cache settings.

- **RadixArk and Inco AI** used foobarbif's Q8_0 GGUF files. The original [Inco AI release](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) is a long-context fine-tune. The default file matches the SHA-256 of the [RadixArk conversion](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF).
- **BlackwellBoy, OceanZ, dari-ai, shunmoridev and momokokong** used local Q8_0 conversions from BF16 safetensors. All 81 tensors per file matched the bytes produced by [the conversion script](../scripts/convert_dflash.py). The script writes a tokenizer-free draft GGUF for this server. It needs Python and NumPy. The target provides the tokenizer, embedding and language model head.
- **san-digital** used its published Q8_0 tensors, with tensor order normalized. The DFlash2 metadata matched.
- **dymoo** was a limited screening of its `attn_mix` Q8_0 weights using the same eight positions and top 16 candidates as the other tests. Its native block size is 16 with 32 candidates. The result cannot be used to judge the full checkpoint. Ferrence's fixed-size selector cannot load that native layout safely. The loader now rejects it.

For example, to convert a compatible checkpoint from its local files, use the source checksum in the manifest.

```bash
cd tp2
python3 scripts/convert_dflash.py config.json model.safetensors draft-Q8_0.gguf \
  --sha256 "$EXPECTED_SHA256"
```

To inspect the recorded data from `tp2/`, run

```bash
python3 scripts/compare_dflash.py benchmarks/drafters.jsonl --overview
python3 scripts/compare_dflash.py benchmarks/drafters.jsonl radix BlackwellBoy --details
python3 scripts/test_dflash.py
```

To measure another drafter, run these commands against an idle test server. Change `name` and restart the server with the next checkpoint before repeating. The client records hashes and metrics. Keep different experiments in separate output files.

```bash
name=radix
for suite in main holdout chat; do
  python3 scripts/bench_dflash.py --url http://127.0.0.1:8080 \
    --label "$name-$suite" --suite "$suite" --tokens 256 --reps 3 --output runs.jsonl
done
python3 scripts/compare_dflash.py runs.jsonl --overview
```
