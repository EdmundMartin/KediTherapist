This is the second rung of the KediTherapist ladder: a dense 25.2M-parameter model (12.6M excluding the embedding table — nearly 3× `pico`'s non-embedding capacity) trained from scratch on a laptop's integrated GPU, reaching a held-out validation loss of **3.601** (perplexity **36.6**, down **0.226 nats** from `pico`) after **600M tokens** (~48 tokens per non-embedding parameter). Compared with `pico`, its opening sentences are noticeably sharper and better grounded in clinical and psychological concepts, and every benchmark's `gold_bpb` improves by ~`0.10–0.11` bits per byte. Like `pico`, it still loses multi-sentence coherence, conflates adjacent concepts, and loops on abstract definitions. It is a research and educational artifact — **not a clinical tool or source of mental-health advice**.

**What it does**

- ✅ **Writes sharper, better-grounded clinical openings.** Prompted with *"When a client feels overwhelmed by anxiety, a therapist can help by"*, it continues *"providing a safe space for them to work through their feelings"* and lists real clinical anxiety-disorder categories (Generalized Anxiety Disorder, Panic Disorder, Obsessive Compulsive Disorder, Separation anxiety). Prompted with *"Active listening in counseling involves"*, it opens with *"listening to and understanding the speaker without judgment"*; prompted with *"In attachment theory, secure attachment develops when"*, it identifies *"a child is in a secure attachment with a primary caregiver"*.
- ✅ **Clear scaling gains over `pico` across all five zero-shot Cloze benchmarks:**
  - **BLiMP (`n=1,000`, 20 phenomena, chance 50%):** **61.4%** `acc_norm` / **68.9%** `acc` (+4.3 / +5.8 pts over `pico`; `gold_bpb` `2.242 → 2.138`)
  - **SciQ (Psychology) (`n=187`, chance 25%):** **57.2%** `acc_norm` / **66.3%** `acc` (+4.8 pts raw `acc` over `pico`; `gold_bpb` `1.884 → 1.770`)
  - **MMLU High School Psychology (`n=605`, chance 25%):** **34.5%** `acc_norm` / **37.7%** `acc` (+4.5 pts raw `acc` over `pico`; `gold_bpb` `1.455 → 1.345`)
  - **MMLU Professional Psychology (`n=681`, chance 25%):** **28.6%** `acc_norm` / **26.3%** `acc` (`gold_bpb` `1.367 → 1.272`)
  - **SocialIQA (`n=1,954`, chance 33.3%):** **40.7%** `acc_norm` / **35.6%** `acc` (`gold_bpb` `2.117 → 2.008`)

**What it can't do**

- ❌ **Clinical accuracy or advice.** This is an unaligned 25.2M-parameter base model. Never rely on it for diagnosis, crisis support, therapeutic guidance, or factual medical/psychological claims.
- ❌ **Concept separation and factual precision.** It still blends adjacent topics (e.g., turning cognitive behavioral therapy into *"12-step… 13-step… 14-step groups"*) and occasionally flips polarity (*"Boundaries in healthy relationships are not healthy, but are healthy"*). Treat every fact, citation, and clinical claim as unreliable.
- ❌ **Sustained multi-paragraph coherence.** While less loop-prone than `pico`, it still falls into repetition loops after a few sentences, especially on abstract definitions (*"the ego is the center of the psyche, the center of the psyche"*).
- ❌ **Instruction following or chat.** Pretrained only — no SFT, preference tuning, or safety alignment yet.
- ❌ **Long context.** Trained at a 1,024-token sequence length (YaRN scaling is implemented in the architecture but not fine-tuned for longer contexts at this size).

**Decoding**

Use sampling with **temperature ≈ 0.7 and top-k ≈ 40** (the defaults of `KediTherapistModel.generate`) and keep `max_new_tokens` moderate (60–100 tokens). Greedy decoding still loops quickly.
