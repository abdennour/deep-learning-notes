# Deep Learning Specialization — Course 5, Week 3: Sequence Models & Attention Mechanism

## Key Terminology Glossary

> Quick-reference definitions for every specialized term introduced or assumed in this week. Terms are grouped by topic and ordered by first appearance.

### Sequence-to-Sequence Models

| Term | Definition |
| :--- | :--- |
| **Encoder-Decoder** | Architecture with two RNNs: the **encoder** reads the input sequence and produces a fixed-length vector; the **decoder** generates the output sequence one token at a time conditioned on that vector. [Sutskever et al., 2014; Cho et al., 2014] |
| **Image Captioning** | Variant where the encoder is a CNN (e.g., pre-trained AlexNet producing a 4096-D vector) and the decoder is an RNN generating a text caption. [Mao et al.; Vinyals et al.; Karpathy & Li] |
| **Conditional Language Model** | The decoder is a language model conditioned on the encoder output: $P(y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle} \mid x)$, rather than modeling $P(y)$. |
| **Greedy Search** | Selecting the single most likely word at each step. Simple but suboptimal — may miss the globally best sequence. |

### Beam Search

| Term | Definition |
| :--- | :--- |
| **Beam Search** | Approximate search algorithm that keeps the top $B$ candidates (beam width) at each decoding step, then expands each. At each step: evaluate $B \times |V|$ candidates, keep top $B$. |
| **Beam Width $B$** | Number of candidates kept at each step. $B=1$ = greedy search. Typical: 3–10 (production), 1000–3000 (research). |
| **Length Normalization** | Dividing the log-probability objective by $T_y^\alpha$ ($\alpha \approx 0.7$) to avoid penalizing longer translations. |
| **Error Analysis (Beam Search)** | Compare $P(y^* \mid x)$ vs $P(\hat{y} \mid x)$: if $P(y^*) > P(\hat{y})$ → beam search at fault; if $P(y^*) \leq P(\hat{y})$ → RNN model at fault. |

### BLEU Score

| Term | Definition |
| :--- | :--- |
| **BLEU Score** | **B**ilingual **E**valuation **U**nder**s**tudy. Automatic metric for evaluating machine-generated text against human references. [Papineni et al., 2002] |
| **Modified Precision $p_n$** | For $n$-grams: ratio of clipped $n$-gram counts (capped at max reference count) to total $n$-gram count in the MT output. |
| **Brevity Penalty (BP)** | Penalizes translations shorter than the reference: $BP = 1$ if $c > r$, else $BP = e^{(1-r/c)}$, where $c$ = candidate length, $r$ = reference length. |

### Attention Model

| Term | Definition |
| :--- | :--- |
| **Attention** | Mechanism that lets the decoder dynamically focus on different parts of the input at each output step, rather than relying on a single fixed-length encoding. [Bahdanau, Cho, & Bengio, 2015] |
| **Attention Weight $\alpha^{\langle t, t' \rangle}$** | How much output step $t$ should attend to input step $t'$. Satisfies $\alpha^{\langle t, t' \rangle} \geq 0$ and $\sum_{t'} \alpha^{\langle t, t' \rangle} = 1$. |
| **Context Vector $c^{\langle t \rangle}$** | Weighted sum of encoder activations: $c^{\langle t \rangle} = \sum_{t'} \alpha^{\langle t, t' \rangle} a^{\langle t' \rangle}$. Fed as input to the decoder at step $t$. |
| **Alignment Model** | A small (typically 1-hidden-layer) neural network that computes $e^{\langle t, t' \rangle}$ from $(s^{\langle t-1 \rangle}, a^{\langle t' \rangle})$ to determine attention weights. |

### Speech Recognition

| Term | Definition |
| :--- | :--- |
| **Spectrogram** | Pre-processing of raw audio: plot of energy at different frequencies over time. Common input representation for speech models. |
| **CTC (Connectionist Temporal Classification)** | Loss function allowing an RNN with many time steps to output a shorter transcript by collapsing repeated characters not separated by a blank token. $\text{``ttt\_h\_eee'' → ``the''}$. [Graves et al.] |
| **Trigger Word Detection** | Detecting a keyword (e.g., "Alexa", "Hey Siri") in a continuous audio stream. RNN outputs 0 normally, 1 right after the trigger word is spoken. |

---

## Lecture 1: Basic Models

### Detailed Lecture Summary
*   **Week overview:** This week covers sequence-to-sequence models (useful for machine translation, speech recognition, and more), beam search, the attention mechanism, and models for audio data.
*   **Sequence-to-sequence (encoder-decoder):** *(Slide 2)*
    *   **Problem setup:** Given a French sentence like "Jane visite l'Afrique en septembre", produce the English translation "Jane is visiting Africa in September." How can a neural network learn to map an input sequence $x$ to an output sequence $y$?
    *   **Encoder RNN** (GRU or LSTM): reads the input words $x^{\langle 1 \rangle}, \dots, x^{\langle T_x \rangle}$ one at a time and produces a single vector representation that captures the meaning of the whole input sentence.
    *   **Decoder RNN:** takes the encoder's output vector as its starting point and generates the output translation $y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle}$ one word at a time until it emits `<EOS>` (end-of-sentence).
    *   Each generated token is fed back as input to the next decoder step — the same autoregressive pattern from language modeling (Week 1).
    *   "One of the most remarkable recent results in deep learning is that this model works" — given enough French-English training pairs, the encoder-decoder actually produces decent translations. [Sutskever, Vinyals, & Le, 2014; Cho et al., 2014]
*   **Image captioning — same architecture, different encoder:** *(Slide 3)*
    *   Replace the encoder RNN with a **CNN** (e.g., a pre-trained AlexNet with the final softmax removed → 4096-D feature vector).
    *   Feed the 4096-D image representation into a decoder RNN → generate a caption word by word (e.g., "a cat sitting on a chair").
    *   Works well especially for short captions. [Mao et al.; Vinyals, Toshev, Bengio, & Erhan; Karpathy & Li]
*   **Key difference from language models (Week 1):**
    *   In language generation, we **sampled** randomly from $P(y)$ to produce novel text.
    *   For translation / captioning, we don't want a random output — we want the **most likely** output, i.e., $\arg\max_y P(y \mid x)$.
    *   This means we need a **search algorithm** to find the best sequence, which leads to Lecture 2 and beam search.

### Key Takeaways
1.  Encoder-decoder is the foundational architecture: encoder reads input → fixed vector → decoder generates output word by word.
2.  The same decoder-side pattern applies to both MT (RNN encoder) and image captioning (CNN encoder) — only the encoder changes.
3.  Unlike Week 1's random sampling, here the goal is $\arg\max_y P(y \mid x)$ — we need a search algorithm (not just greedy word-by-word selection).
4.  The architecture works remarkably well given sufficient training data.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Encoder-Decoder** | Encoder reads input → fixed vector → decoder generates output word by word, autoregressive. | المرمّز يقرأ الدخل → متجه ثابت → المفكّك يولّد الخرج كلمة بكلمة، ذاتي الانحدار. |
| **Image Captioning** | Same architecture: CNN encoder (e.g., AlexNet 4096-D) replaces RNN encoder → RNN decoder → caption. | نفس البنية: مرمّز CNN (مثل AlexNet 4096 بعد) يحل محل مرمّز RNN → مفكّك RNN → وصف. |
| **Goal** | Find $\arg\max_y P(y \mid x)$, not random sampling. Need a search algorithm. | إيجاد $\arg\max_y P(y \mid x)$، وليس أخذ عينات عشوائية. نحتاج خوارزمية بحث. |

---

## Lecture 2: Picking the Most Likely Sentence

### Detailed Lecture Summary
*   **Machine translation as a conditional language model:** *(Slide 4)*
    *   Recall from Week 1: a **language model** estimates $P(y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle})$ — the probability of any sentence. Its decoder starts from a zero vector.
    *   A **machine translation model** has the exact same decoder structure, but instead of starting from $\vec{0}$, it is conditioned on the encoder's representation of the input sentence $x$.
    *   This makes it a **conditional language model**: $P(y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle} \mid x)$ — "what is the probability of this English translation, given the French input?"
*   **Goal — find the most likely translation:** *(Slide 5)*

$$\arg\max_y P(y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle} \mid x)$$

    *   We don't want to sample at random from this distribution (which might sometimes give a good translation, sometimes an awkward one, sometimes a terrible one). We want the single best output.
*   **Why greedy search fails:** *(Slide 6)*
    *   **Greedy search** picks the single most likely word at each step: best first word → best second word given first → etc.
    *   Problem: locally optimal choices don't guarantee the globally best sentence.
    *   **Concrete example:** Given "Jane visite l'Afrique en septembre":
        *   Greedy might pick "Jane is going…" (because "going" is a more common English word after "Jane is"), leading to the verbose "Jane is going to be visiting Africa in September."
        *   But "Jane visits Africa in September" is the better, more succinct translation with higher overall $P(y \mid x)$.
    *   The greedy path locked in "is going" early, missing the globally optimal sentence.
*   **Why exhaustive search is impossible:**
    *   With a vocabulary of 10,000 words and translations up to 10 words long, there are $10{,}000^{10}$ possible sentences — far too many to enumerate.
    *   We need an **approximate search algorithm** that tries to find $\arg\max_y P(y \mid x)$ without checking every possibility.
*   **Solution:** Beam search (next lecture).

### Key Takeaways
1.  MT is a conditional language model: same decoder as a language model, but conditioned on the encoder's representation of $x$ instead of $\vec{0}$.
2.  Greedy search picks the best word at each step, but this is locally optimal — it can lock into suboptimal early choices that lead to a worse overall sentence.
3.  Exhaustive search over $|V|^{T_y}$ possible sentences is computationally impossible, so we need an approximate search algorithm.
4.  The key shift from Week 1: we're no longer sampling — we need the single most likely output.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Conditional LM** | Same decoder as LM, but starts from encoder output instead of $\vec{0}$. Models $P(y \mid x)$. | نفس المفكّك كنموذج اللغة، لكن يبدأ من خرج المرمّز بدلاً من $\vec{0}$. يُنمذج $P(y \mid x)$. |
| **Greedy Search Failure** | Picks best word each step. Locally optimal but may lock into suboptimal paths early. | اختيار أفضل كلمة كل خطوة. أمثل محلياً لكن قد يتقيد بمسارات دون أمثل مبكراً. |
| **Search Space** | $|V|^{T_y}$ — exponentially large, impossible to enumerate. Need approximate search. | $|V|^{T_y}$ — كبير أُسّياً، مستحيل عدّه. نحتاج بحثاً تقريبياً. |

---

## Lecture 3: Beam Search

### Detailed Lecture Summary
*   **Context — why beam search?** *(Slides 7–8)*
    *   In machine translation (and speech recognition), we want the **best, most likely** output — not a random sample. The goal is $\arg\max_y P(y \mid x)$.
    *   Greedy search (picking the single best word at each step) is locally optimal but often misses the globally best sentence (as shown in Lecture 2).
    *   Exhaustive search over all $|V|^{T_y}$ possible sentences is computationally impossible.
    *   **Beam search** is the most widely used approximate search algorithm to bridge this gap — it explores multiple promising candidates in parallel without exhaustive enumeration.
*   **The beam width parameter $B$:**
    *   Controls how many candidate partial translations are kept at each decoding step.
    *   Think of it as "how many hypotheses the algorithm considers simultaneously."
*   **Algorithm walkthrough:** *(Slides 7–8)*
    *   **Step 1 (first word):** Run the French input through the encoder → decoder's first softmax gives $P(y^{\langle 1 \rangle} \mid x)$ over all $|V|$ words. Keep the top $B$ most likely first words.
    *   **Step 2 (second word):** For each of the $B$ first-word candidates, feed that word back into the decoder and evaluate $P(y^{\langle 2 \rangle} \mid x, y^{\langle 1 \rangle})$ over all $|V|$ second words. This gives $B \times |V|$ candidate pairs, scored by the joint probability:
$$P(y^{\langle 1 \rangle}, y^{\langle 2 \rangle} \mid x) = P(y^{\langle 1 \rangle} \mid x) \cdot P(y^{\langle 2 \rangle} \mid x, y^{\langle 1 \rangle})$$
        Keep only the top $B$ pairs.
    *   **Repeat** for each subsequent position — always expanding $B$ candidates, scoring $B \times |V|$ possibilities, and pruning back down to $B$ — until `<EOS>` or max length.
*   **Concrete example ($B = 3$, vocab $|V| = 10{,}000$):**
    *   Step 1: softmax over 10,000 words → keep top 3: "in", "Jane", "September".
    *   Step 2: expand each of 3 candidates × 10,000 words = 30,000 pairs → keep top 3: "in September", "Jane is", "Jane visits". Notice: "September" as a first word is now eliminated — beam search can drop earlier candidates when better paths emerge.
    *   Step 3: same process → e.g., "in September Jane", "Jane is visiting", "Jane visits Africa".
    *   Continue until the algorithm produces complete sentences (ending in `<EOS>`), e.g., "Jane visits Africa in September."
*   **Implementation efficiency:** Each step requires only $B$ copies of the decoder network (one per surviving candidate) — **not** $B \times |V|$ copies. The softmax output of each copy efficiently scores all $|V|$ next words at once.
*   **Beam width trade-offs:**
    *   $B = 1$: reduces exactly to greedy search.
    *   Larger $B$: finds better translations but is slower and uses more memory.
    *   Typical values: $B = 3$–$10$ in production systems; $B = 1000$–$3000$ in research.
    *   Diminishing returns beyond a moderate $B$.

### Key Takeaways
1.  Beam search solves the core problem of sequence decoding: finding the most likely output without exhaustive search over $|V|^{T_y}$ possibilities.
2.  It works by keeping top $B$ candidates at each step, expanding each, and pruning back to $B$ — a controlled breadth-first exploration.
3.  Only $B$ network copies are needed per step (not $B \times |V|$), making it computationally practical.
4.  Earlier candidates can be eliminated as the search progresses — first-word choices are not locked in.
5.  $B = 1$ = greedy search. Typical production $B$: 3–10. Diminishing returns for very large $B$.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Why Beam Search** | Greedy is suboptimal; exhaustive is infeasible. Beam search is the practical middle ground. | الجشع دون أمثل؛ الشامل مستحيل. بحث الحزمة هو الحل العملي الوسط. |
| **Beam Width $B$** | Number of candidate hypotheses kept per step. 3–10 typical in production. | عدد الفرضيات المرشحة المحتفظ بها لكل خطوة. 3–10 نموذجي في الإنتاج. |
| **Per-Step Process** | Expand $B$ candidates × $|V|$ words → score $B \times |V|$ → prune to top $B$. | توسيع $B$ مرشحين × $|V|$ كلمة → تقييم $B \times |V|$ → تقليم لأفضل $B$. |
| **Efficiency** | Only $B$ decoder copies, not $B \times |V|$. Softmax scores all words at once. | فقط $B$ نسخ مفكّك، وليس $B \times |V|$. Softmax يقيّم كل الكلمات دفعة واحدة. |
| **$B = 1$** | Greedy search. Larger $B$ → better but slower, with diminishing returns. | بحث جشع. $B$ أكبر → أفضل لكن أبطأ، مع عوائد متناقصة. |

---

## Lecture 4: Refinements to Beam Search

### Detailed Lecture Summary
*   **Context:** The basic beam search from Lecture 3 works, but two practical problems arise when you actually implement it: (1) multiplying many small probabilities causes numerical issues, and (2) the objective inherently favors short sentences. This lecture introduces two fixes — log probabilities and length normalization — plus practical guidance on choosing $B$.
*   **Problem 1 — Numerical underflow from probability products:** *(Slide 9)*
    *   Beam search maximizes $P(y \mid x) = \prod_{t=1}^{T_y} P(y^{\langle t \rangle} \mid x, y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$.
    *   Each factor is a probability $< 1$ (often much less than 1). Multiplying many such numbers together produces a tiny number that can underflow to zero in floating-point arithmetic.
    *   **Fix:** Take the log and maximize the sum of log probabilities instead:

$$\arg\max_y \sum_{t=1}^{T_y} \log P(y^{\langle t \rangle} \mid x, y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$$

    *   Since $\log$ is strictly monotonically increasing, the same $y$ that maximizes the product also maximizes the log-sum — the ranking of candidates is preserved, but numerically stable.
*   **Problem 2 — Bias toward short translations:** *(Slide 9)*
    *   Longer sentences require multiplying more terms $< 1$ (or equivalently, summing more negative log-probs), so they always score lower. The model is biased toward outputting very short translations.
    *   **Fix — Length normalization:** Divide the objective by $T_y^\alpha$:

$$\arg\max_y \frac{1}{T_y^\alpha} \sum_{t=1}^{T_y} \log P(y^{\langle t \rangle} \mid x, y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$$

    *   $\alpha = 1$: full normalization (average log-prob per word). $\alpha = 0$: no normalization at all. $\alpha = 0.7$: common heuristic that works well in practice (a "hack" without deep theoretical justification, but empirically effective).
*   **Practical beam search end-to-end:** *(Slide 10)*
    *   Run beam search expanding candidates up to a max length (e.g., 30 words).
    *   You accumulate sentences of length 1, 2, 3, … up to 30, always keeping the top $B$ per length.
    *   At the end, score **all** candidate complete sentences using the normalized log-likelihood objective.
    *   Pick the single sentence with the highest score as the final translation.
*   **Choosing the beam width $B$:** *(Slide 10)*
    *   **Large $B$:** considers more possibilities → better results, but slower and more memory.
    *   **Small $B$:** faster, lower memory, but worse results.
    *   $B = 3$ in the running example is on the small side. In production systems, $B \approx 10$ is common; $B = 100$ would be very large for production. Research papers sometimes use $B = 1000$–$3000$ to squeeze out the last bit of performance.
    *   **Diminishing returns:** the jump from $B = 1$ (greedy) to $B = 3$ to $B = 10$ is huge; the gain from $B = 1000$ to $B = 3000$ is much smaller.
    *   Unlike exact search algorithms (BFS, DFS), beam search is an **approximate/heuristic** algorithm — it runs much faster but is not guaranteed to find the global optimum.

### Key Takeaways
1.  Use $\sum \log P$ instead of $\prod P$ to avoid numerical underflow — same ranking, numerically stable.
2.  Length normalization ($T_y^\alpha$, $\alpha \approx 0.7$) prevents the model from favoring short translations.
3.  At the end: score all complete candidate sentences with the normalized objective, pick the best.
4.  Beam width trade-off: huge gains from $B = 1$ → $B = 10$; diminishing returns beyond that.
5.  Beam search is approximate — fast but not guaranteed to find the globally optimal output.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Log Probabilities** | $\sum \log P$ instead of $\prod P$. Same ranking, avoids underflow. | $\sum \log P$ بدلاً من $\prod P$. نفس الترتيب، يتجنب الانخفاض العددي. |
| **Length Normalization** | Divide by $T_y^\alpha$ ($\alpha \approx 0.7$) to remove bias toward short outputs. | قسمة على $T_y^\alpha$ ($\alpha \approx 0.7$) لإزالة الانحياز نحو المخرجات القصيرة. |
| **End-to-End Process** | Run beam search to max length → score all candidates → pick highest. | تشغيل بحث الحزمة حتى الطول الأقصى → تقييم كل المرشحين → اختيار الأعلى. |
| **Beam Width Trade-off** | $B = 10$ typical production. Huge gains to ~10, diminishing returns after. | $B = 10$ نموذجي في الإنتاج. مكاسب كبيرة حتى ~10، عوائد متناقصة بعدها. |

---

## Lecture 5: Error Analysis in Beam Search

### Detailed Lecture Summary
*   **Context — why this matters:** When your translation is bad, there are two possible culprits: the **RNN model** (encoder + decoder) or the **beam search algorithm**. It's tempting to just increase $B$ (like it's tempting to just collect more data) — but that may not help if the model itself is the problem. This lecture gives you a systematic way to diagnose which component is at fault, directly applying the error-analysis mindset from Course 3.
*   **The two components of the system:**
    *   **RNN model** (encoder + decoder): computes $P(y \mid x)$ — the probability the model assigns to any output sentence.
    *   **Beam search**: an approximate search that tries to find $\arg\max_y P(y \mid x)$, keeping only $B$ candidates.
*   **The diagnostic method:** *(Slides 11–12)*
    *   Take a dev set example where the algorithm produced a bad translation $\hat{y}$, and the human reference is $y^*$.
    *   **Concrete example:** French input "Jane visite l'Afrique en septembre" → human: "Jane visits Africa in September" ($y^*$) vs. model output: "Jane visited Africa last September" ($\hat{y}$, changes meaning — bad).
    *   Feed both $y^*$ and $\hat{y}$ through the RNN to compute $P(y^* \mid x)$ and $P(\hat{y} \mid x)$.
    *   **Case 1:** $P(y^* \mid x) > P(\hat{y} \mid x)$ → The model actually assigns higher probability to the correct translation, but beam search failed to find it. **Beam search is at fault.** Its one job was to find the $y$ that maximizes $P(y \mid x)$, and it missed $y^*$.
    *   **Case 2:** $P(y^* \mid x) \leq P(\hat{y} \mid x)$ → The model itself ranks the worse translation higher. Beam search did its job correctly (it found what the model thinks is best) — the problem is that the **RNN model is at fault** for assigning the wrong probabilities.
*   **Systematic error analysis process:**
    *   Go through all bad translations in the dev set. For each, classify as beam fault (B) or model fault (R).
    *   Compute the fraction attributable to each.
    *   **If beam search is responsible for many errors** → increase $B$, or investigate search-related improvements.
    *   **If the model is responsible** → apply Course 3 techniques: more training data, regularization, different architecture, etc.
*   **Subtlety with length normalization:** If you used the normalized log-likelihood objective (Lecture 4), compare the **normalized scores**, not raw probabilities, to be consistent with what beam search was actually optimizing.

### Key Takeaways
1.  A bad translation could be the beam search's fault (failed to find the best $y$) or the model's fault (assigns wrong probabilities) — and the fix is completely different for each.
2.  The diagnostic: compute $P(y^* \mid x)$ and $P(\hat{y} \mid x)$ — whichever is higher tells you who's at fault.
3.  Systematically classify all dev set errors to decide where to invest effort: increase $B$ vs. improve the model.
4.  This is a general pattern: whenever you have an approximate optimization algorithm (beam search) optimizing an objective from a learned model (RNN), you can separate errors this way.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Diagnostic Question** | Is the search (beam) or the model (RNN) responsible for bad translations? | هل البحث (الحزمة) أم النموذج (RNN) مسؤول عن الترجمات السيئة؟ |
| **Case 1 (Beam Fault)** | $P(y^*) > P(\hat{y})$: model knows the right answer, beam search missed it. | $P(y^*) > P(\hat{y})$: النموذج يعرف الإجابة الصحيحة، بحث الحزمة فاتها. |
| **Case 2 (Model Fault)** | $P(y^*) \leq P(\hat{y})$: model ranks the worse translation higher. | $P(y^*) \leq P(\hat{y})$: النموذج يصنّف الترجمة الأسوأ أعلى. |
| **Action** | Beam fault → increase $B$. Model fault → more data, regularization, better architecture. | خطأ حزمة → زيادة $B$. خطأ نموذج → بيانات أكثر، تنظيم، بنية أفضل. |

---

## Lecture 6: BLEU Score (Optional)

### Detailed Lecture Summary
*   **The core problem — how do you evaluate MT?** *(Slides 13–16)*
    *   Unlike image recognition (one right answer), a French sentence can have **multiple equally good** English translations. So you can't just measure exact-match accuracy.
    *   **Example:** "Le chat est sur le tapis" → Reference 1: "The cat is on the mat" / Reference 2: "There is a cat on the mat." Both are perfectly fine.
    *   **The BLEU score** (**B**ilingual **E**valuation **U**nder**s**tudy) gives an automatic way to measure how close a machine translation is to any of the human references. The intuition: if the MT output is close to any reference, it gets a high score. [Papineni, Roukos, Ward, & Zhu, 2002]
*   **Why naive precision fails:**
    *   If the MT output is "the the the the the the the", every word appears in the references → naive precision = 7/7 = 100%. Clearly wrong.
*   **Modified precision (unigrams) $p_1$:**
    *   Give each word credit only up to the **maximum number of times** it appears in any single reference.
    *   "the" appears at most 2× in any one reference → clipped count = 2. So $p_1 = 2/7$.
*   **Modified precision (bigrams) $p_2$:**
    *   Same clipping principle but for pairs of consecutive words.
    *   **Example:** MT output "the cat the cat on the mat" → bigrams: (the cat)×2, (cat the)×1, (cat on)×1, (on the)×1, (the mat)×1. Clip each at max reference count → clipped sum = 4. Total bigrams = 6 → $p_2 = 4/6$.
*   **General $n$-gram modified precision:**

$$p_n = \frac{\displaystyle\sum_{\text{n-gram} \in \hat{y}} \text{count}_{\text{clip}}(\text{n-gram})}{\displaystyle\sum_{\text{n-gram} \in \hat{y}} \text{count}(\text{n-gram})}$$

    *   If the MT output exactly matches any reference, $p_n = 1.0$ for all $n$.
*   **Combined BLEU score:** *(Slide 16)*
    *   By convention, combine $p_1$ through $p_4$ (unigrams to 4-grams):

$$\text{BLEU} = BP \cdot \exp\!\left(\frac{1}{4}\sum_{n=1}^{4} \log p_n\right)$$

    *   This is essentially the geometric mean of $p_1$–$p_4$, times a brevity penalty.
    *   **Brevity Penalty (BP):** Short outputs can easily achieve high precision (most words they emit are correct). BP penalizes translations shorter than the reference:

$$BP = \begin{cases} 1 & \text{if } c > r \\ e^{(1 - r/c)} & \text{if } c \leq r \end{cases}$$

    *   $c$ = candidate length, $r$ = reference length.
*   **Why BLEU was revolutionary:**
    *   Before BLEU, evaluating MT required expensive human evaluation for every change.
    *   BLEU gave a **single-number metric** that, while not perfect, allowed rapid comparison of systems and accelerated the entire field of machine translation research.
    *   Also used for **image captioning** evaluation (compare generated caption to reference captions).
    *   **Not used for speech recognition** — speech recognition requires near-exact match, so simpler word-error-rate metrics work.
    *   In practice, nobody implements BLEU from scratch — open-source implementations are widely available.

### Key Takeaways
1.  BLEU addresses the core MT evaluation challenge: multiple valid translations exist, so exact-match accuracy doesn't work.
2.  Modified precision clips $n$-gram counts at the max reference count, preventing trivially high scores from repeated words.
3.  The final score combines $p_1$–$p_4$ (geometric mean) + brevity penalty for short outputs.
4.  If MT output exactly matches any reference, all $p_n = 1.0$.
5.  BLEU as a single-number metric was revolutionary for accelerating MT research — enabling rapid system comparison without human evaluation.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Core Problem** | Multiple valid translations → can't use exact-match accuracy. | ترجمات صحيحة متعددة → لا يمكن استخدام دقة التطابق التام. |
| **Modified Precision** | Clip $n$-gram count at max count in any single reference. | قص عدد $n$-gram عند أقصى عدد في أي مرجع واحد. |
| **BLEU Formula** | $BP \cdot \exp(\frac{1}{4}\sum_{n=1}^{4} \log p_n)$. Geometric mean of $p_1$–$p_4$ + brevity penalty. | $BP \cdot \exp(\frac{1}{4}\sum_{n=1}^{4} \log p_n)$. المتوسط الهندسي لـ $p_1$–$p_4$ + عقوبة الإيجاز. |
| **Brevity Penalty** | $BP = e^{(1-r/c)}$ if $c \leq r$; else 1. Prevents gaming with short outputs. | $BP = e^{(1-r/c)}$ إذا $c \leq r$؛ وإلا 1. يمنع التلاعب بمخرجات قصيرة. |
| **Impact** | Single-number metric that accelerated MT research. Also used for image captioning. | مقياس رقم واحد سرّع أبحاث الترجمة الآلية. يُستخدم أيضاً لوصف الصور. |

---

## Lecture 7: Attention Model Intuition

### Detailed Lecture Summary
*   **Context — the bottleneck problem with encoder-decoder:** *(Slides 17–18)*
    *   All week so far, we've used an encoder-decoder architecture: one RNN reads the entire input, producing a single fixed-length vector, and a second RNN generates the translation from that vector.
    *   This works well for **short sentences**, achieving high BLEU scores later.
    *   But for **long sentences** (30–40+ words), performance drops significantly. The BLEU score curve rises for moderate lengths and then falls off for long sentences.
    *   **Why?** The encoder must compress the *entire* input into one vector — for a very long sentence, that's asking the network to memorize everything at once, which is extremely difficult.
*   **Human analogy — translators work piece by piece:**
    *   A human translator doesn't read an entire paragraph, memorize it all, and then produce a translation from memory. Instead, they read a few words, translate that part, look at the next part, translate that, and so on.
    *   The attention model mimics this: rather than relying on one bottleneck vector, it lets the decoder **look at different parts of the input** at each output step.
*   **Attention model intuition — the architecture:** *(Slides 18–19)* [Bahdanau, Cho, & Bengio, 2015 — "one of the most influential, seminal papers in deep learning"]
    *   **Input side:** A **bidirectional RNN** processes the input sentence, computing a rich set of features $a^{\langle t' \rangle}$ for each input position $t'$ (capturing context from both left and right).
    *   **Output side:** A **forward-only RNN** (decoder) generates the translation, with hidden states denoted $s^{\langle t \rangle}$ (not $a$ — to avoid confusion with the encoder activations).
    *   **At each output step $t$:** The decoder computes a set of **attention weights** $\alpha^{\langle t, t' \rangle}$, one per input position. These weights tell the decoder "how much should I pay attention to input word $t'$ when generating output word $t$?"
    *   Example: When generating the first word "Jane", the decoder should primarily attend to the first French word "Jane" (and maybe a few nearby words), not to words at the end of the sentence.
    *   The attention weights define a **context vector** $c^{\langle t \rangle}$ — a weighted combination of the input features — which is fed as input to the decoder at step $t$.
    *   For the next output word, a **new set** of attention weights is computed, focusing on a potentially different part of the input.
*   **Result:** No single bottleneck vector — each output step has its own context, attending to a local window of the input. This eliminates the performance drop for long sentences.
*   **Key dependencies (fleshed out in Lecture 8):**
    *   $\alpha^{\langle t, t' \rangle}$ depends on: (1) the decoder's previous hidden state $s^{\langle t-1 \rangle}$ (what has been generated so far), and (2) the encoder features $a^{\langle t' \rangle}$ (what's at input position $t'$).

### Key Takeaways
1.  The encoder-decoder bottleneck: compressing the entire input into one vector degrades performance on long sentences (BLEU drops for 30+ words).
2.  Attention mimics how humans translate: piece by piece, not memorize-everything-then-translate.
3.  At each output step, the decoder computes attention weights over all input positions, forming a context vector that lets it focus on the relevant part of the input.
4.  Architecture: bidirectional RNN (input features) + forward RNN (decoder) + learned attention weights at each step.
5.  The attention model [Bahdanau et al., 2015] is one of the most influential ideas in deep learning — it has spread far beyond MT.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Bottleneck Problem** | Single vector encoding forces the network to memorize everything — degrades for long sentences. | ترميز متجه واحد يُجبر الشبكة على حفظ كل شيء — يتدهور للجمل الطويلة. |
| **Human Analogy** | Translators work piece by piece, not memorize-then-translate. Attention mimics this. | المترجمون يعملون جزءاً بجزء، وليس حفظ ثم ترجمة. الانتباه يحاكي ذلك. |
| **Attention Mechanism** | At each output step, compute attention weights → context vector → decoder focuses on relevant input parts. | في كل خطوة خرج، حساب أوزان الانتباه → متجه السياق → المفكّك يركز على أجزاء الدخل المعنية. |
| **Architecture** | BRNN (input features $a^{\langle t' \rangle}$) + forward RNN (decoder states $s^{\langle t \rangle}$) + attention weights $\alpha^{\langle t, t' \rangle}$. | BRNN (سمات الدخل $a^{\langle t' \rangle}$) + RNN أمامي (حالات المفكّك $s^{\langle t \rangle}$) + أوزان الانتباه $\alpha^{\langle t, t' \rangle}$. |

---

## Lecture 8: Attention Model

### Detailed Lecture Summary
*   **Context:** This lecture formalizes the intuition from Lecture 7 — defining exactly how the context vector, attention weights, and alignment model work, with all the math.
*   **Input features via bidirectional RNN:** *(Slide 20)*
    *   A bidirectional RNN (GRU or LSTM, with LSTMs more common in practice) processes the input sentence.
    *   For each input position $t'$: forward activation $\overrightarrow{a}^{\langle t' \rangle}$ and backward activation $\overleftarrow{a}^{\langle t' \rangle}$.
    *   Concatenated into a single feature vector: $a^{\langle t' \rangle} = [\overrightarrow{a}^{\langle t' \rangle};\; \overleftarrow{a}^{\langle t' \rangle}]$ — this captures context from both directions around word $t'$.
*   **The context vector — a weighted sum of input features:** *(Slide 20)*
    *   At each output step $t$, the decoder receives a **context vector** $c^{\langle t \rangle}$:

$$c^{\langle t \rangle} = \sum_{t'=1}^{T_x} \alpha^{\langle t, t' \rangle}\, a^{\langle t' \rangle}$$

    *   This is a weighted sum of all encoder features, where each $\alpha^{\langle t, t' \rangle}$ controls how much output step $t$ attends to input position $t'$.
    *   The context vector is what allows each output step to focus on a different part of the input sentence.
*   **Attention weights — ensuring they form a valid distribution:** *(Slide 20)*
    *   Requirements: $\alpha^{\langle t, t' \rangle} \geq 0$ and $\sum_{t'} \alpha^{\langle t, t' \rangle} = 1$ (a probability distribution over input positions).
    *   Achieved via **softmax** over intermediate scores $e^{\langle t, t' \rangle}$:

$$\alpha^{\langle t, t' \rangle} = \frac{\exp\!\left(e^{\langle t, t' \rangle}\right)}{\displaystyle\sum_{t'=1}^{T_x} \exp\!\left(e^{\langle t, t' \rangle}\right)}$$

*   **The alignment model — computing $e^{\langle t, t' \rangle}$:**
    *   A **small neural network** (typically just 1 hidden layer, since it's computed many times) that takes two inputs:
        *   $s^{\langle t-1 \rangle}$: the decoder's hidden state from the **previous** step (we don't have $s^{\langle t \rangle}$ yet because the context feeds into computing it).
        *   $a^{\langle t' \rangle}$: the encoder feature at input position $t'$.
    *   **Intuition:** "Given what I've generated so far ($s^{\langle t-1 \rangle}$), how relevant is input position $t'$ ($a^{\langle t' \rangle}$) for generating the next word?"
    *   No closed-form function is assumed — the network learns the right alignment function through backpropagation and gradient descent.
*   **The decoder as a standard RNN with context inputs:**
    *   The decoder is a regular forward-only RNN. At each step $t$, it receives: (1) the previous output word, (2) the context vector $c^{\langle t \rangle}$, and (3) the previous hidden state $s^{\langle t-1 \rangle}$.
    *   This looks like a standard sequence model, except the context vectors replace the single bottleneck encoding.
*   **Computational cost:**
    *   The attention mechanism has $O(T_x \times T_y)$ parameters — quadratic in the lengths.
    *   For MT, where neither $T_x$ nor $T_y$ is typically very long (< 50 words), this is acceptable. Research exists on reducing this cost.
*   **Applications beyond MT:**
    *   **Image captioning with attention** [Xu et al., 2015]: attend to different parts of an image when generating each word of a caption.
    *   **Date normalization** (programming exercise): input dates in various formats, output standardized format — attention learns which part of the input corresponds to month, day, year.
    *   **Visualization:** Plotting attention weight matrices shows that the model learns to align corresponding input and output words — all learned automatically through backpropagation.

### Key Takeaways
1.  The context vector $c^{\langle t \rangle} = \sum_{t'} \alpha^{\langle t, t' \rangle} a^{\langle t' \rangle}$ is a weighted sum of encoder features — the core of the attention mechanism.
2.  Attention weights are computed via softmax over scores $e^{\langle t, t' \rangle}$, ensuring they sum to 1.
3.  The alignment model is a small NN taking $(s^{\langle t-1 \rangle}, a^{\langle t' \rangle})$ — learning through backpropagation which input positions are relevant for each output step.
4.  Quadratic cost $O(T_x \cdot T_y)$ — acceptable for typical sentence lengths.
5.  The attention mechanism generalizes beyond MT: image captioning, date normalization, and more — one of the most powerful ideas in deep learning.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Context Vector** | $c^{\langle t \rangle} = \sum_{t'} \alpha^{\langle t,t' \rangle} a^{\langle t' \rangle}$ — weighted sum of encoder features, replacing the bottleneck. | $c^{\langle t \rangle} = \sum_{t'} \alpha^{\langle t,t' \rangle} a^{\langle t' \rangle}$ — مجموع موزون لسمات المرمّز، يحل محل عنق الزجاجة. |
| **Attention Weights** | $\alpha^{\langle t,t' \rangle} = \text{softmax}(e^{\langle t,t' \rangle})$ over $t'$. Non-negative, sum to 1. | $\alpha^{\langle t,t' \rangle} = \text{softmax}(e^{\langle t,t' \rangle})$ على $t'$. غير سالبة، مجموعها 1. |
| **Alignment Model** | Small NN: inputs $(s^{\langle t-1 \rangle}, a^{\langle t' \rangle})$. Learns "how relevant is input $t'$ for output $t$?" | شبكة عصبية صغيرة: مدخلات $(s^{\langle t-1 \rangle}, a^{\langle t' \rangle})$. تتعلم "ما مدى صلة الدخل $t'$ بالخرج $t$؟" |
| **Cost** | $O(T_x \cdot T_y)$ — quadratic but acceptable for typical MT lengths. | $O(T_x \cdot T_y)$ — تربيعي لكن مقبول لأطوال الترجمة النموذجية. |
| **Beyond MT** | Image captioning [Xu et al., 2015], date normalization, and more. | وصف الصور [Xu et al., 2015]، تسوية التواريخ، وغيرها. |

---

## Lecture 9: Speech Recognition

### Detailed Lecture Summary
*   **Context — applying sequence-to-sequence to audio:** One of the most exciting developments with sequence models has been highly accurate speech recognition. This lecture shows how the same encoder-decoder / attention ideas apply to audio data.
*   **The problem:** Given an audio clip $x$ (a raw waveform — tiny fluctuations in air pressure over time), produce the text transcript $y$ (e.g., "the quick brown fox"). *(Slides 22–24)*
*   **Pre-processing — from waveform to spectrogram:**
    *   The human ear doesn't process raw waveforms directly — it measures energy at different **frequencies** over time. Speech models do something similar.
    *   Raw audio → **spectrogram** (or filter bank features): a 2D representation with time on the horizontal axis, frequency on the vertical axis, and color intensity representing energy. This is the standard input representation for speech models.
*   **The end-to-end deep learning revolution:**
    *   Historically, speech recognition systems relied on **phonemes** — hand-engineered basic units of sound (e.g., "the" = "duh" + "eh" sound). Linguists hypothesized that breaking audio into phonemes was the best approach.
    *   With end-to-end deep learning, phoneme representations are **no longer necessary**. Models map directly from audio features to text transcripts, learning everything in between automatically.
    *   **What made this possible:** Much larger datasets. Academic: 300–3,000 hours of transcribed audio. Commercial systems: **10,000–100,000+ hours**. Larger data + deep learning = the key driver of progress.
*   **Approach 1 — Attention model:**
    *   Same architecture as machine translation: input audio features at different time frames → attention model → output transcript character/word by character/word.
*   **Approach 2 — CTC (Connectionist Temporal Classification):** *(Slide 24)* [Graves, Fernández, Gomez, & Schmidhuber]
    *   **The length mismatch problem:** A 10-second audio clip at 100 Hz = 1,000 input time steps. But "the quick brown fox" has only 19 characters. How can an RNN with 1,000 outputs produce a 19-character transcript?
    *   **Architecture:** A deep bidirectional LSTM with the **same number of input and output time steps** (1,000 in, 1,000 out).
    *   **The CTC rule — collapsing repeated characters:** The network outputs characters with a special **blank** token (\_). The CTC rule: collapse repeated characters **not separated by a blank**.
    *   **Example:** Output "ttt\_h\_eee\_\_\_⎵\_\_\_qqq…" → collapsed to "the q…"
    *   Key distinction: blank (\_) ≠ space (⎵). The space character is a real output; the blank is a special "no new character" token.
    *   This allows the network to output 1,000 characters (with lots of repetitions and blanks) that collapse down to the correct 19-character transcript.
*   **State of the field:** Building a production-scale speech recognition system requires significant effort and very large datasets. Both attention and CTC approaches are viable.

### Key Takeaways
1.  Speech recognition = audio → spectrogram → text. The spectrogram (frequency × time × energy) is the standard input preprocessing.
2.  End-to-end deep learning eliminated the need for hand-engineered phoneme representations — models learn directly from audio to text.
3.  The key enabler was much larger datasets (10K–100K+ hours for commercial systems).
4.  Two viable approaches: attention model (same as MT) and CTC (handles the length mismatch between 1,000 audio frames and 19 characters).
5.  CTC collapses repeated characters not separated by blank — the blank token (≠ space) is the key mechanism.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Spectrogram** | Raw audio → frequency × time × energy. Standard input for speech models (similar to human ear). | صوت خام → تردد × زمن × طاقة. الدخل القياسي لنماذج الكلام (مشابه للأذن البشرية). |
| **End-to-End** | Audio → text directly. No hand-engineered phonemes. Enabled by large datasets. | صوت → نص مباشرة. بدون فونيمات يدوية. أُتيح بمجموعات بيانات كبيرة. |
| **CTC** | RNN outputs 1,000 chars (with blanks/repeats) → collapse rule → 19-char transcript. Blank ≠ space. | RNN يُخرج 1,000 حرف (مع فوارغ/تكرارات) → قاعدة الطي → نص 19 حرف. الفارغ ≠ المسافة. |
| **Data Scale** | Academic: 300–3K hours. Commercial: 10K–100K+ hours. Larger data = key driver. | أكاديمي: 300–3 آلاف ساعة. تجاري: +10K–100K ساعة. بيانات أكبر = المحرك الرئيسي. |

---

## Lecture 10: Trigger Word Detection

### Detailed Lecture Summary
*   **Context — the practical application:** With the rise of speech recognition, more and more devices can be woken up by voice. Trigger word (keyword) detection is the technology behind "Alexa", "Hey Siri", "OK Google" — detecting a specific keyword in a continuous audio stream. Unlike full speech recognition, this is a simpler problem that can be built with a smaller, more reasonable amount of data. *(Slides 25–26)*
*   **Real-world examples:** Amazon Echo (Alexa), Apple Siri (Hey Siri), Google Home (OK Google), Baidu DuerOS (小度你好). Beyond commercial products: fun projects like turning on a lamp with a trigger word, or making your computer respond to "computer, activate."
*   **Architecture:**
    *   Audio → compute spectrogram features $x^{\langle 1 \rangle}, x^{\langle 2 \rangle}, \dots$ → feed into an RNN.
    *   **Target labels:** A binary output $y^{\langle t \rangle}$ at each time step.
        *   $y^{\langle t \rangle} = 0$ for all time steps where the trigger word has not just been said.
        *   $y^{\langle t \rangle} = 1$ right after the trigger word finishes.
    *   If the trigger word is spoken again later in the audio, set $y = 1$ again after each occurrence.
*   **The class imbalance problem:**
    *   The vast majority of time steps have $y = 0$; only a tiny number have $y = 1$ → highly imbalanced training data.
    *   **Practical hack:** Instead of outputting a single 1 at the exact moment the trigger word ends, output $y = 1$ for **several consecutive time steps** after the trigger word (a short window). This slightly evens out the ratio of 1s to 0s and makes the model easier to train.
    *   This is acknowledged as a "hack" — not theoretically elegant, but it works in practice.
*   **State of the field:** The literature on trigger word detection is still evolving — no wide consensus on the single best algorithm. The approach described here is one effective method.
*   **Note:** The fact that trigger word detection can be described on one slide is a testament to how much deep learning and sequence model knowledge the course has built up.

### Key Takeaways
1.  Trigger word detection is a simpler, practical application of sequence models — detecting a keyword in continuous audio, not full transcription.
2.  Architecture: spectrogram → RNN → binary output per time step (0 = no trigger, 1 = trigger word just ended).
3.  Key challenge: extreme class imbalance (far more 0s than 1s). Fix: output 1 for a short window after the trigger word, not just one time step.
4.  The field is still evolving — this is one effective approach, not the only one.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Task** | Detect a keyword ("Alexa", "Hey Siri") in continuous audio. Simpler than full speech recognition. | كشف كلمة مفتاحية ("Alexa"، "Hey Siri") في صوت مستمر. أبسط من التعرف الكامل على الكلام. |
| **Architecture** | Spectrogram → RNN → binary output $y^{\langle t \rangle}$ per time step. | مخطط طيفي → RNN → خرج ثنائي $y^{\langle t \rangle}$ لكل خطوة زمنية. |
| **Labels** | 0 before trigger word, 1 right after it ends. Multiple triggers → multiple 1-windows. | 0 قبل الكلمة المفتاحية، 1 مباشرة بعد انتهائها. عدة كلمات مفتاحية → عدة نوافذ 1. |
| **Imbalance Fix** | Output 1 for several consecutive time steps (not just one) to balance the dataset. A practical hack. | خرج 1 لعدة خطوات زمنية متتالية (ليس واحدة فقط) لموازنة البيانات. حيلة عملية. |

---

# Overall Summary

## Course 5, Week 3 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | Basic Models | Encoder-decoder for MT & image captioning. Encoder → fixed vector → decoder generates output. Goal: $\arg\max_y P(y \mid x)$, not sampling. |
| 2 | Most Likely Sentence | MT = conditional LM ($P(y \mid x)$). Greedy search is locally optimal but globally suboptimal. $|V|^{T_y}$ too large for exhaustive search → need approximate search. |
| 3 | Beam Search | Keep top $B$ candidates per step, expand each, prune back to $B$. $B=1$ = greedy. Typical $B$: 3–10 production, 1K–3K research. Only $B$ decoder copies needed. |
| 4 | Beam Search Refinements | $\sum \log P$ instead of $\prod P$ (avoids underflow). Length normalization: $T_y^\alpha$, $\alpha \approx 0.7$ (removes short-sentence bias). Score all candidates at end, pick best. |
| 5 | Error Analysis | Is beam search or the model at fault? $P(y^*) > P(\hat{y})$ → beam fault (increase $B$). $P(y^*) \leq P(\hat{y})$ → model fault (more data, regularization, better architecture). |
| 6 | BLEU Score | Automatic MT evaluation for multiple valid references. Modified $n$-gram precision (clipped counts) + brevity penalty. $BP \cdot \exp(\frac{1}{4}\sum \log p_n)$. Single-number metric that accelerated MT research. |
| 7 | Attention Intuition | Encoder-decoder bottleneck: one vector can't capture long sentences. Attention: decoder focuses on relevant input parts per step, like human translators working piece by piece. |
| 8 | Attention Model | $\alpha^{\langle t,t' \rangle} = \text{softmax}(e^{\langle t,t' \rangle})$. Context: $c^{\langle t \rangle} = \sum \alpha \cdot a$. Small NN computes $e$ from $(s^{\langle t-1 \rangle}, a^{\langle t' \rangle})$. Cost $O(T_x T_y)$. Generalizes to image captioning, date normalization. |
| 9 | Speech Recognition | Audio → spectrogram → text. End-to-end (no phonemes). Two approaches: attention model or CTC (collapses repeated chars via blank token). Enabled by 10K–100K+ hours of data. |
| 10 | Trigger Word Detection | Detect keyword in continuous audio. RNN: 0 normally, 1 after trigger word. Output 1 for short window to fix class imbalance. Simpler than full speech recognition. |
