This is the smallest KediTherapist: a dense 12.8M-parameter model (4.4M excluding the embedding table — about two thirds of the model is the embedding table) trained from scratch on a laptop's integrated GPU, reaching a held-out validation loss of **3.827** (perplexity **45.9**) after **410M tokens** (~93 tokens per non-embedding parameter). It stays consistently in the register of psychology, therapy, and counseling prose, writes short grammatical sentences, and beats chance across all five domain and linguistic Cloze benchmarks, but it loses the thread after a sentence or two, loops frequently, and invents statistics and citations. It is a research and educational artifact — the bottom rung of the KediTherapist scaling ladder — **not a clinical tool or source of mental-health advice**.

**What it does**

- ✅ **Stays squarely in domain.** Given psychology or therapy prompts, it continues in the right clinical/educational vocabulary and paragraph register: *"When a client feels overwhelmed by anxiety, a therapist can help by"* → *"asking the client what's happening as it's affecting how they feel"*; *"In cognitive behavioral therapy,"* → *"In most cases, CBT helps individuals to identify and change thought patterns and behaviors"*; *"Active listening in counseling involves"* → *"Active listening encourages discussion of issues and concerns… allowing the individual to express their concerns and needs"*.
- ✅ **Recognizes core concepts by neighborhood.** Prompted with *"According to Freud, the ego"*, it immediately pulls in `id`, `ego`, and `superego`; prompted with attachment theory, it references attachment patterns and early stages — even when it cannot keep the exact definitions straight.
- ✅ **Zero-shot Cloze benchmarks (all above chance):** **SciQ (Psychology) 58.8%** (`n=187`, chance 25%), **MMLU High School Psychology 33.7%** (`n=605`, chance 25%), **MMLU Professional Psychology 27.8%** (`n=681`, chance 25%), **SocialIQA 40.0%** (`n=1,954`, chance 33.3%), and **BLiMP 57.1%** `acc_norm` / **63.1%** `acc` (`n=1,000` stratified across 20 phenomena, chance 50%).

**What it can't do**

- ❌ **Clinical accuracy or advice.** This is an unaligned 12.8M-parameter base model. Never rely on it for diagnosis, crisis support, therapeutic guidance, or factual medical/psychological claims.
- ❌ **Facts, citations, and numbers.** It confidently fabricates statistics and attributions (e.g., *"10-11 percent of individuals with ASD…"*, *"According to the National Institute of Mental Health (NIMH), 'the first step towards healthy health is eating healthy'"*). Treat every percentage, study, and quote as invented.
- ❌ **Multi-sentence coherence.** After one or two solid sentences it loses track of the argument and falls into local repetition loops (*"Behaviors that are behaviors that are behavioral…"*, *"asking the client what's happening at first and asking the client what's happening at first"*).
- ❌ **Instruction following or chat.** Pretrained only — no SFT, preference tuning, or safety alignment yet.
- ❌ **Long context.** Trained at a 1,024-token sequence length (YaRN scaling is implemented in the architecture but not fine-tuned for longer contexts at this size).

**Decoding**

Greedy decoding loops almost immediately. Use sampling with **temperature ≈ 0.7 and top-k ≈ 40** (the defaults of `KediTherapistModel.generate`), keep `max_new_tokens` short (40–80 tokens), and expect to sample a few seeds.
