# Deep Learning Specialization — Course 5, Week 4: Transformer Network

## Key Terminology Glossary

> Quick-reference definitions for every specialized term introduced or assumed in this week. Terms are ordered by first appearance.

| Term | Definition |
| :--- | :--- |
| **Transformer** | Neural network architecture based on self-attention and multi-head attention, enabling parallel processing of entire sequences. Replaces recurrence with attention. [Vaswani et al., 2017, "Attention Is All You Need"] |
| **Self-Attention** | Mechanism that computes a context-aware representation for each word by attending to all other words in the same sequence using Query, Key, and Value vectors. |
| **Query ($q$)** | Vector derived from a word's embedding ($q^{\langle i \rangle} = W^Q x^{\langle i \rangle}$). Represents "what question does this word ask about its context?" |
| **Key ($k$)** | Vector derived from a word's embedding ($k^{\langle i \rangle} = W^K x^{\langle i \rangle}$). Represents "what information does this word offer as an answer?" |
| **Value ($v$)** | Vector derived from a word's embedding ($v^{\langle i \rangle} = W^V x^{\langle i \rangle}$). Represents "what content does this word contribute to the representation?" |
| **Scaled Dot-Product Attention** | $\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V$. Division by $\sqrt{d_k}$ prevents dot products from growing too large. |
| **Multi-Head Attention** | Running self-attention $h$ times in parallel with different learned projections, then concatenating: $\text{MultiHead}(Q,K,V) = \text{concat}(\text{head}_1, \dots, \text{head}_h)\, W_0$. Each head can learn a different relationship (e.g., "what's happening?", "when?", "who?"). |
| **Head** | A single self-attention computation with its own $W_i^Q, W_i^K, W_i^V$ matrices. |
| **Positional Encoding** | Sine/cosine vectors added to word embeddings to inject position information: $PE_{(pos,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right)$,  $PE_{(pos,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$. |
| **Encoder Block** | Sub-network: Multi-Head Attention → Add & Norm → Feed-Forward NN → Add & Norm. Repeated $N$ times (typically $N = 6$). |
| **Decoder Block** | Sub-network: Masked Multi-Head Attention → Add & Norm → Multi-Head Attention (K, V from encoder; Q from decoder) → Add & Norm → Feed-Forward NN → Add & Norm. Repeated $N$ times. |
| **Masked Multi-Head Attention** | Multi-head attention in the decoder that masks (hides) future positions so the model can only attend to already-generated tokens. Used during training to simulate autoregressive generation. |
| **Add & Norm** | Residual connection (like ResNet) followed by layer normalization (similar to batch norm). Passes positional information through the network and speeds up learning. |
| **Residual Connection** | Shortcut that adds the input of a sub-layer to its output, helping gradients flow and preserving positional information. |
| **Cross-Attention** | Multi-head attention in the decoder where $Q$ comes from the decoder and $K$, $V$ come from the encoder output. Lets the decoder attend to the input sentence. |
| **BERT** | Bidirectional Encoder Representations from Transformers. A transformer-based model (encoder only) pre-trained on large text corpora. Mentioned as an iteration built on the original transformer. |
| **DistilBERT** | A smaller, distilled version of BERT. Mentioned alongside BERT as a post-"Attention Is All You Need" development. |

---

## Lecture 1: Transformer Network Intuition

### Detailed Lecture Summary
*   **Context — "one of the most exciting developments in deep learning":** *(Slides 2–3)*
    *   The transformer is an architecture that "has completely taken the NLP world by storm" — many of the most effective algorithms for NLP today are based on it. This and the next three lectures walk through the architecture piece by piece.
*   **Motivation — the sequential bottleneck of RNN/GRU/LSTM:** *(Slide 2)*
    *   As sequence-to-sequence tasks become more complex, so do the models:
        *   **RNN:** Simple recurrent units. Suffers from vanishing gradients; hard to capture long-range dependencies.
        *   **GRU:** Added gates to control information flow — more complex, better at long-range dependencies.
        *   **LSTM:** Forget, update, and output gates — even more complex but better at long sequences.
    *   **Common limitation:** All three are **sequential** — each time step depends on the previous one. "Each unit was like a bottleneck to the flow of information, because to compute the output of this final unit, you first had to compute the outputs of all of the units that come before." No parallelism possible.
*   **The Transformer idea — attention + CNN-style parallelism:** *(Slide 3)*
    *   **Key insight:** Process the entire sequence **in parallel**, akin to how a CNN can process many pixels at once, rather than one word at a time from left to right.
    *   "The major innovation of the transformer architecture is combining the use of attention-based representations and a CNN, convolutional neural network, style of processing."
    *   [Vaswani et al., 2017, "Attention Is All You Need"] — Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan Gomez, Łukasz Kaiser, Illia Polosukhin. (Note: Łukasz Kaiser is also a co-instructor of the NLP specialization with deeplearning.ai.)
*   **Two key building blocks:**
    1.  **Self-Attention:** For a sentence of $n$ words, compute $n$ attention-based representations $A^{\langle 1 \rangle}, \dots, A^{\langle n \rangle}$ — all in parallel. Each representation is context-aware.
    2.  **Multi-Head Attention:** "Basically a for loop over the self-attention process" — multiple versions (heads) of these representations, each capturing a different aspect (e.g., what action? when? who?).

### Key Takeaways
1.  RNN → GRU → LSTM: increasingly powerful but always sequential — each unit is a bottleneck.
2.  The transformer's major innovation: combine attention-based representations with CNN-style parallel processing of the entire sequence at once.
3.  Two core mechanisms: self-attention (context-aware per-word representations) and multi-head attention (multiple perspectives in parallel).
4.  The transformer "has completely taken the NLP world by storm" — the dominant architecture for NLP and beyond.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Sequential Bottleneck** | RNN/GRU/LSTM: each step waits for the previous — "each unit was like a bottleneck." No parallelism. | RNN/GRU/LSTM: كل خطوة تنتظر السابقة — "كل وحدة كانت كعنق زجاجة." لا توازي. |
| **Transformer Innovation** | Combine attention-based representations with CNN-style parallel processing of the entire sequence. | الجمع بين تمثيلات قائمة على الانتباه ومعالجة متوازية بأسلوب CNN للتسلسل بأكمله. |
| **Key Blocks** | Self-Attention (context-aware per-word representations, all in parallel) + Multi-Head Attention (multiple heads, each asking a different question). | انتباه ذاتي (تمثيلات واعية بالسياق لكل كلمة، بالتوازي) + انتباه متعدد الرؤوس (عدة رؤوس، كل منها يسأل سؤالاً مختلفاً). |
| **Impact** | "Has completely taken the NLP world by storm." Foundation for most modern NLP systems. | "اجتاح عالم NLP بالكامل." أساس لمعظم أنظمة NLP الحديثة. |

---

## Lecture 2: Self-Attention

### Detailed Lecture Summary
*   **Context — "the most important core idea behind what makes transformer networks work":**
    *   "If you can get the main idea behind this video, you'll understand the most important core idea behind what makes transformer networks work." Self-attention is the foundation everything else builds on.
*   **From RNN attention to self-attention:**
    *   Previously (Week 3), attention was used *with* sequential RNNs — computing how much each decoder step should attend to each encoder position.
    *   Self-attention is different: it computes attention-based representations **within a single sequence**, in a CNN-like parallel style rather than sequential RNN processing.
*   **Goal:** For each word in the input, compute a **context-aware representation** — not just a static word embedding. *(Slides 5–6)*
    *   Example: "l'Afrique" — is it a historical site? A holiday destination? The second-largest continent? The representation $A^{\langle 3 \rangle}$ should capture that someone is **visiting** Africa (context from surrounding words).
*   **Query, Key, Value vectors:**
    *   For each word $x^{\langle i \rangle}$:

$$q^{\langle i \rangle} = W^Q x^{\langle i \rangle}, \quad k^{\langle i \rangle} = W^K x^{\langle i \rangle}, \quad v^{\langle i \rangle} = W^V x^{\langle i \rangle}$$

    *   $W^Q$, $W^K$, $W^V$ are **learned** parameter matrices.
    *   The names come from "a loose analogy to a concept in databases where you can have queries and also key-value pairs."
*   **Intuition — Q, K, V as questions and answers:**
    *   **Query** ($q^{\langle 3 \rangle}$ for "l'Afrique"): "What's happening there?" — Africa asks a question about its context.
    *   **Key**: Each word advertises what information it holds (e.g., $k^{\langle 1 \rangle}$: "I'm a person", $k^{\langle 2 \rangle}$: "I'm an action").
    *   **Value**: The actual content a word contributes once selected as relevant.
    *   **The matching process:** Compute $q^{\langle 3 \rangle} \cdot k^{\langle t' \rangle}$ for every word $t'$ in the sentence. The dot product measures "how good an answer is word $t'$ to the question asked by word 3?"
    *   **Concrete walkthrough:** $q^{\langle 3 \rangle} \cdot k^{\langle 2 \rangle}$ (query for Africa · key for "visite") has the **largest** dot product → "visite" is the most relevant answer → Africa is understood as a visiting destination.
*   **Step-by-step computation of $A^{\langle 3 \rangle}$:** *(Slide 6)*
    1.  Compute dot products $q^{\langle 3 \rangle} \cdot k^{\langle t' \rangle}$ for all $t' = 1, \dots, T_x$.
    2.  Apply softmax over these dot products → attention weights (a probability distribution over input words).
    3.  Weighted sum of value vectors: $A^{\langle 3 \rangle} = \sum_{t'} \text{softmax}(\cdot)\, v^{\langle t' \rangle}$.
    *   Repeat the same process for all other words to get $A^{\langle 1 \rangle}$ through $A^{\langle 5 \rangle}$.
*   **Vectorized form (Scaled Dot-Product Attention):** *(Slide 6)*

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

    *   $Q$, $K$, $V$ are matrices stacking all query/key/value vectors.
    *   $\sqrt{d_k}$ scaling: "The term in the denominator is just to scale the dot product so it doesn't explode." This is why it's called **scaled dot-product attention**.
*   **Key advantage:** "The word l'Afrique isn't some fixed word embedding. Instead, it lets the self-attention mechanism realize that l'Afrique is the destination of a visite, and thus compute a richer, more useful representation for this word." The representation adapts to context — different sentences produce different representations for the same word.

### Key Takeaways
1.  Self-attention is "the most important core idea behind what makes transformer networks work."
2.  Each word gets Q, K, V vectors via learned matrices $W^Q$, $W^K$, $W^V$. Q asks a question, K advertises what information a word has, V provides the content.
3.  Attention weights: softmax of scaled dot products $q \cdot k / \sqrt{d_k}$.
4.  Output: weighted sum of value vectors → context-aware representation that adapts to surrounding words (unlike fixed word embeddings).
5.  The entire computation is parallelizable — all words' representations computed simultaneously.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Core Idea** | Self-attention is the most important mechanism behind transformers — context-aware representations for each word, computed in parallel. | الانتباه الذاتي هو الآلية الأهم في المحوّلات — تمثيلات واعية بالسياق لكل كلمة، تُحسب بالتوازي. |
| **Q, K, V** | $q = W^Q x$, $k = W^K x$, $v = W^V x$. Query asks a question, Key advertises info, Value provides content. Named by analogy to database queries. | $q = W^Q x$, $k = W^K x$, $v = W^V x$. الاستعلام يسأل سؤالاً، المفتاح يعلن عن معلومات، القيمة توفر المحتوى. تسمية بتشبيه بقواعد البيانات. |
| **Scaled Dot-Product** | $\text{softmax}(QK^T / \sqrt{d_k})\, V$. Scaling prevents dot products from exploding. | $\text{softmax}(QK^T / \sqrt{d_k})\, V$. التحجيم يمنع انفجار حاصل الضرب النقطي. |
| **Contextual Embedding** | "l'Afrique" is no longer a fixed embedding — self-attention realizes it's a visiting destination. Representation adapts per context. | "l'Afrique" لم تعد تضميناً ثابتاً — الانتباه الذاتي يدرك أنها وجهة زيارة. التمثيل يتكيّف حسب السياق. |

---

## Lecture 3: Multi-Head Attention

### Detailed Lecture Summary
*   **Context — "basically just a big for loop over the self-attention mechanism":** *(Slide 8)*
    *   "The notation gets a little bit complicated, but the thing to keep in mind is basically just a big for loop over the self-attention mechanism." Each iteration of that loop is called a **head**.
*   **Idea:** Run self-attention multiple times in parallel, each with its own learned projection matrices.
    *   Each run = one **head**. Number of heads = $h$ (typically 8).
    *   "You can think of each of these heads as a different feature, and when you pass these features to a neural network, you can calculate a very rich representation of the sentence."
*   **Per-head computation:**

$$\text{head}_i = \text{Attention}(W_i^Q Q,\; W_i^K K,\; W_i^V V)$$

    *   $W_i^Q$, $W_i^K$, $W_i^V$ are head-specific learned matrices — applied on top of the base Q, K, V.
*   **Intuition — each head asks a different question (concrete walkthrough for "l'Afrique"):**
    *   **Head 1** ($W_1^Q, W_1^K, W_1^V$): Learns to ask "What's happening?" → The inner product between the "visite" key and the "l'Afrique" query is highest → "visite" is most relevant. Africa is a visiting destination.
    *   **Head 2** ($W_2^Q, W_2^K, W_2^V$): Learns to ask "When?" → The inner product between the "septembre" key and the "l'Afrique" query is highest → September is the time context.
    *   **Head 3** ($W_3^Q, W_3^K, W_3^V$): Learns to ask "Who?" → The inner product between the "Jane" key and the "l'Afrique" query is highest → Jane is the person associated with Africa.
    *   Each head produces its own 5-word representation ($A^{\langle 1 \rangle}$ through $A^{\langle 5 \rangle}$), capturing a different aspect.
*   **Combining heads:**

$$\text{MultiHead}(Q, K, V) = \text{concat}(\text{head}_1, \text{head}_2, \dots, \text{head}_h)\, W_0$$

    *   Concatenate all $h$ head outputs into one matrix, then multiply by $W_0$ to project back to the desired dimension.
*   **Parallelism — not actually a sequential for loop:**
    *   Although described as a "for loop" for intuition, "in practice, you can actually compute all the heads in parallel instead of sequentially" — no head's value depends on any other head.
*   **Result:** A much richer representation — each word is described from **multiple perspectives** simultaneously (action, time, agent, etc.), which is far more informative for downstream tasks like translation.

### Key Takeaways
1.  Multi-head attention = $h$ parallel self-attention computations with different projections — conceptually a "for loop" over self-attention.
2.  Each head captures a different relationship (What's happening? When? Who?) by learning its own $W_i^Q, W_i^K, W_i^V$.
3.  Outputs concatenated and projected: $\text{concat}(\text{heads}) \cdot W_0$.
4.  Despite the "for loop" description, all heads are computed in parallel — no interdependencies.
5.  The result is a much richer, multi-perspective representation than a single self-attention pass.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **What is a Head** | One self-attention computation with its own $W_i^Q, W_i^K, W_i^V$. Each head asks a different question about the context. | حسبة انتباه ذاتي واحدة بمصفوفاتها $W_i^Q, W_i^K, W_i^V$. كل رأس يسأل سؤالاً مختلفاً عن السياق. |
| **Concrete Example** | Head 1 finds "visite" (action), Head 2 finds "septembre" (time), Head 3 finds "Jane" (person) — all for the word "l'Afrique". | الرأس 1 يجد "visite" (فعل)، الرأس 2 يجد "septembre" (زمن)، الرأس 3 يجد "Jane" (شخص) — كلها لكلمة "l'Afrique". |
| **Multi-Head Formula** | $\text{concat}(\text{head}_1, \dots, \text{head}_h) W_0$. Typically $h = 8$. | $\text{concat}(\text{head}_1, \dots, \text{head}_h) W_0$. عادة $h = 8$. |
| **Parallelism** | All heads computed in parallel — no head depends on another. Described as a "for loop" only for intuition. | جميع الرؤوس تُحسب بالتوازي — لا رأس يعتمد على آخر. يُوصف كـ "حلقة" فقط للتوضيح. |

---

## Lecture 4: Transformer Network

### Detailed Lecture Summary
*   **Context:** This lecture assembles self-attention and multi-head attention into the full encoder-decoder transformer architecture, and adds the remaining "bells and whistles" that make it work: positional encoding, residual connections, layer normalization, masking, and the output layers.
*   **Full architecture overview:** *(Slide 10)* [Vaswani et al., 2017]

#### Encoder
*   **Input:** Word embeddings + **positional encoding** (added element-wise). Also includes `<SOS>` (start of sentence) and `<EOS>` (end of sentence) tokens.
*   **Encoder block** (repeated $N$ times, typically $N = 6$):
    1.  **Multi-Head Attention** (Q, K, V all come from the same input — this is self-attention).
    2.  **Add & Norm** (residual connection + layer normalization).
    3.  **Feed-Forward Neural Network** (position-wise, same for each position — "helps determine what interesting features there are in the sentence").
    4.  **Add & Norm**.
*   Output: contextualized representations for all input tokens — passed to the decoder.

#### Decoder — Autoregressive Generation (Step by Step)
*   The decoder generates the output translation **one token at a time** (autoregressive):
    1.  **Start:** Only the `<SOS>` token is known. Feed it into the decoder.
    2.  **First multi-head attention block (masked):** Computes self-attention on the generated output so far (just `<SOS>` at first).
    3.  **Second multi-head attention block (cross-attention):** $Q$ comes from the decoder's previous sub-layer, $K$ and $V$ come from the **encoder output**.
        *   **Intuition:** "The input down here is whatever you've translated of the sentence so far, and so this will ask a query to say, what of the start of sentence, and it will then pull context from K and V, which is translated from the French version of the sentence, to then try to decide what is the next word in the sequence to generate."
    4.  **Feed-Forward Neural Network** → **Linear layer** → **Softmax** → predicted next word (hopefully "Jane").
    5.  Feed "Jane" back as input alongside `<SOS>`. Now the query comes from `<SOS>` + "Jane": "Given Jane, what is the most appropriate next word?" → hopefully "visits".
    6.  Continue: "visits" → "Africa" → "in" → "September" → `<EOS>`. Done.
*   **Decoder block** (repeated $N$ times, typically $N = 6$):
    1.  **Masked Multi-Head Attention:** Self-attention on generated output so far; future tokens are masked.
    2.  **Add & Norm**.
    3.  **Multi-Head Attention (cross-attention):** $K$ and $V$ from the **encoder** output; $Q$ from the **decoder's** previous sub-layer.
    4.  **Add & Norm**.
    5.  **Feed-Forward Neural Network**.
    6.  **Add & Norm**.
*   After $N$ decoder blocks: **Linear layer → Softmax** → predicted next word.

#### Positional Encoding — Injecting Word Order
*   **The problem:** Self-attention has no notion of word order — "Is this word the first word in the sentence, in the middle, the last word in the sentence?" Position can be extremely important to translation.
*   **Solution:** Sine/cosine functions with different frequencies for each dimension:

$$PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

*   $pos$ = position in the sequence, $i$ = dimension index, $d$ = embedding dimension.
*   **Concrete example (d = 4):**
    *   For the word "Jane" at position 1: the positional vector $P^{\langle 1 \rangle}$ has 4 values computed from the sine/cosine formulas at pos=1. Dimension $i=0$ uses a higher-frequency sinusoid; dimension $i=1$ uses a lower-frequency sinusoid.
    *   For "l'Afrique" at position 3: $P^{\langle 3 \rangle}$ reads off different values from the same curves at pos=3. "The first two values may be very similar because they're roughly the same height, but by using these multiple sines and cosines, looking across all four values, $P^{\langle 3 \rangle}$ will be a different vector than $P^{\langle 1 \rangle}$."
*   Each position gets a **unique** vector. The positional encoding is **added** directly to the word embedding: $x^{\langle i \rangle} + P^{\langle i \rangle}$, so "each of the word vectors is also influenced or colored with where in the sentence the word appears."
*   **Output shape:** $d \times T$ (embedding dimension × sequence length), preserved through all layers.

#### Masked Multi-Head Attention (Training)
*   During training, the full correct output is available (e.g., "Jane visits Africa in September").
*   "What masking does is it blocks out the last part of the sentence to mimic what the network will need to do at test time."
*   "All that masked multi-head attention does is it repeatedly pretends that the network had perfectly translated, say, the first few words and hides the remaining words to see if, given a perfect first part of the translation, whether the neural network can predict the next word in the sequence accurately."
*   This avoids the need to generate one word at a time during training — much more efficient.

#### Residual Connections & Add & Norm
*   Skip connections (like ResNet) added around every sub-layer.
*   "Their purpose in this case is to pass along positional information through the entire architecture" — without them, positional encoding injected at the input would be lost.
*   **Layer normalization** (called "Add & Norm", similar to batch norm): applied after each residual addition → "helps speed up learning."
*   The Add & Norm pattern is repeated throughout both encoder and decoder.

#### Beyond the Original Paper
*   "Since the paper Attention Is All You Need came out, there have been many other iterations of this model, such as **BERT** or **DistilBERT**" — explored in the week's programming exercises.

### Key Takeaways
1.  Encoder: $N \times$ (Multi-Head Attention → Add & Norm → FFN → Add & Norm). Q, K, V all from the same input (self-attention).
2.  Decoder: $N \times$ (Masked MHA → Add & Norm → Cross-Attention MHA with encoder K, V and decoder Q → Add & Norm → FFN → Add & Norm) → Linear → Softmax.
3.  **Cross-attention intuition:** Decoder Q asks "given what I've generated so far, what's the next word?" and pulls context from encoder K, V (the French input).
4.  Positional encoding via sine/cosine injected by addition into embeddings — critical because self-attention is position-agnostic.
5.  Masked attention during training prevents the decoder from seeing future tokens, simulating autoregressive generation efficiently.
6.  Residual connections pass positional information through the network; layer normalization speeds up learning.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Encoder** | $N \times$ [MHA → Add\&Norm → FFN → Add\&Norm]. Q, K, V from same input (self-attention). | $N \times$ [MHA → إضافة وتسوية → FFN → إضافة وتسوية]. Q, K, V من نفس الدخل (انتباه ذاتي). |
| **Decoder** | $N \times$ [Masked MHA → Cross-Attention MHA (K,V from encoder, Q from decoder) → FFN] with Add\&Norm at each step. | $N \times$ [MHA مقنّع → MHA متقاطع (K,V من المرمّز، Q من المفكّك) → FFN] مع إضافة وتسوية عند كل خطوة. |
| **Cross-Attention Intuition** | Decoder Q: "Given what I've generated, what's next?" Pulls context from encoder K, V (the input sentence). | Q المفكّك: "بناءً على ما ولّدته، ما التالي؟" يسحب السياق من K, V المرمّز (جملة الدخل). |
| **Positional Encoding** | $\sin(pos / 10000^{2i/d})$, $\cos(pos / 10000^{2i/d})$. Added to embeddings. Each position gets a unique vector. | $\sin(pos / 10000^{2i/d})$، $\cos(pos / 10000^{2i/d})$. تُضاف إلى التضمينات. كل موضع يحصل على متجه فريد. |
| **Masked MHA** | Hides future tokens during training. "Pretends the network had perfectly translated the first few words and hides the remaining words." | يخفي الرموز المستقبلية أثناء التدريب. "يتظاهر بأن الشبكة ترجمت الكلمات الأولى بشكل مثالي ويخفي الباقي." |
| **Add & Norm** | Residual + layer norm. Passes positional info through the architecture; speeds up learning. | متبقي + تسوية طبقة. يمرر معلومات الموضع عبر البنية؛ يسرّع التعلم. |
| **Output** | Linear → Softmax → predicted next word. Autoregressive: each prediction fed back as input. | طبقة خطية → Softmax → الكلمة التالية المتوقعة. ذاتي الانحدار: كل توقع يُعاد كدخل. |
| **Beyond** | BERT, DistilBERT, and other iterations built on the transformer. | BERT، DistilBERT، وتكرارات أخرى بُنيت على المحوّل. |

---

# Overall Summary

## Course 5, Week 4 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | Transformer Intuition | RNN/GRU/LSTM are increasingly powerful but sequentially bottlenecked. The transformer's major innovation: combine attention-based representations with CNN-style parallel processing. "Has completely taken the NLP world by storm." |
| 2 | Self-Attention | "The most important core idea behind transformers." Each word gets Q, K, V vectors ($W^Q x$, $W^K x$, $W^V x$). Scaled dot-product attention: $\text{softmax}(QK^T / \sqrt{d_k})\, V$. Produces context-aware representations (not fixed embeddings). |
| 3 | Multi-Head Attention | "A big for loop over self-attention" — $h$ parallel heads, each asking a different question (What? When? Who?). $\text{concat}(\text{heads})\, W_0$. All heads independent → computed in parallel. |
| 4 | Transformer Network | Full encoder-decoder: Encoder ($N \times$ self-attention MHA + FFN + Add\&Norm) → Decoder ($N \times$ masked MHA + cross-attention MHA with encoder K,V + FFN + Add\&Norm) → Linear → Softmax. Positional encoding ($\sin/\cos$) added to embeddings. Masked attention simulates autoregressive generation during training. Residual connections pass positional info. Led to BERT, DistilBERT, etc. |
