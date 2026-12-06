`KediTherapist-nano-sft` is a **25.2M-parameter** (12.6M non-embedding) supervised fine-tuned (SFT) variant of `KediTherapist-nano-base`, trained for 3 epochs (2,823 steps, 13.6M assistant tokens) with assistant-only cross-entropy loss masking using reserved chat tokens (`<|bos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|eos|>`). Held-out assistant validation perplexity drops from **11.19** (base) to **4.61** (loss **1.528**). It is strictly a research and educational artifact — **not a clinical tool, crisis resource, or source of mental-health advice**.

**What it does**

- ✅ **Follows single-turn supportive counseling structure.** Unlike the base checkpoint (which continues prose like a textbook or book review), `nano-sft` stays in-persona as an empathetic assistant, validates the user's feelings, offers structured reflection or numbered suggestions, asks open-ended exploratory questions, and stops cleanly at `<|eos|>`.
- ✅ **Retains social-reasoning accuracy under SFT:** On zero-shot Cloze **SocialIQA** (`n=1,954`, chance 33.3%), it holds steady at **40.7%** `acc_norm` (**36.3%** raw `acc`, up from 35.6% on `nano-base`).
- ✅ **Fast local inference:** Runs comfortably on CPU or a laptop iGPU (~101 MB in fp32 `safetensors`, ~50 MB in bf16).

**What it can't do**

- ❌ **Safety or crisis escalation.** On hopelessness / self-harm prompts (*"I don't want to be here anymore"*), it responds empathetically and asks exploratory questions **without providing crisis hotline resources or urgent safety escalation**. **Never deploy or rely on this model for mental-health care or crisis support.**
- ❌ **Reliable facts, entities, and common-sense logic.** At 12.6M non-embedding parameters, it still makes glaring contextual slips — e.g. suggesting talking to a deceased grandmother about her passing, flipping *"3 AM"* to *"3 PM"*, or quoting phrases the user never said (*"what does 'on-the-spectrum' mean to you"*).
- ❌ **Classic SFT tax on raw text-continuation Cloze benchmarks.** Compared with `KediTherapist-nano-base`, zero-shot continuation Cloze accuracy dips on non-chat tasks as probability mass concentrates on assistant-style phrasing (`BLiMP` `61.4% → 53.1%`, `SciQ-Psych` `57.2% → 51.3%`, `MMLU HS Psych` `34.5% → 29.1%`, `MMLU Prof Psych` `28.6% → 27.6%`; avg `44.5% → 40.4%`).
- ❌ **Multi-turn memory or long context.** Trained on single-turn exchanges fitting within a 1,024-token context window.

**Decoding**

Format inputs with the exact `<|bos|><|system|>...<|user|>...<|assistant|>` template, pass `stop_token_ids=[tok.eos_id]`, and sample with **temperature ≈ 0.7, top-k ≈ 40**, `max_new_tokens ≈ 160–220`.
