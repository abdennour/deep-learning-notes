# Deep Learning Specialization — Course 5, Week 1: Recurrent Neural Networks

## Key Terminology Glossary

> Quick-reference definitions for every specialized term introduced or assumed in this week. Terms are grouped by topic and ordered by first appearance.

### Sequence Models & Notation

| Term | Definition |
| :--- | :--- |
| **Sequence Model** | A model designed to handle data where the order matters — inputs, outputs, or both are sequences. Applications: speech recognition, NLP, music generation, DNA analysis, video recognition. |
| **$x^{\langle t \rangle}$** | The $t$-th element of the input sequence. E.g., the $t$-th word in a sentence. |
| **$y^{\langle t \rangle}$** | The $t$-th element of the output sequence. E.g., whether the $t$-th word is a person's name (0/1). |
| **$T_x$, $T_y$** | Lengths of the input and output sequences respectively. Can differ across examples: $T_x^{(i)}$ for the $i$-th training example. |
| **One-Hot Encoding** | Representing a word as a vector of size $|V|$ (vocabulary size) with a single 1 at the word's index and 0 everywhere else. |
| **Vocabulary / Dictionary** | A fixed list of words (e.g., 10,000 or 30,000–50,000 in practice). Words not in the vocabulary are replaced with `<UNK>` (unknown word token). |
| **`<EOS>`** | End-of-sentence token appended to training sequences to let the model learn when sentences end. |
| **Named Entity Recognition (NER)** | Identifying and classifying named entities (people, organizations, locations, etc.) in text. |

### RNN Architecture

| Term | Definition |
| :--- | :--- |
| **Recurrent Neural Network (RNN)** | A neural network that processes sequences step by step, passing a hidden activation $a^{\langle t \rangle}$ from each time step to the next. Shares parameters across all time steps. |
| **Hidden State $a^{\langle t \rangle}$** | The activation vector at time step $t$, carrying information from all previous time steps. Initialized as $a^{\langle 0 \rangle} = \vec{0}$. |
| **$W_{aa}$, $W_{ax}$, $W_{ya}$** | Weight matrices: $W_{aa}$ governs hidden→hidden, $W_{ax}$ governs input→hidden, $W_{ya}$ governs hidden→output. Shared across all time steps. |
| **$W_a$** | Compact notation: $W_a = [W_{aa} \mid W_{ax}]$ (horizontal stacking). Multiplied by $[a^{\langle t-1 \rangle}; x^{\langle t \rangle}]$ (vertical stacking of vectors). |
| **Backpropagation Through Time (BPTT)** | Backpropagation applied to the unrolled RNN: gradients flow from right to left (backwards in time) through all time steps. |

### RNN Architectures

| Term | Definition |
| :--- | :--- |
| **Many-to-Many ($T_x = T_y$)** | Input and output sequences have the same length. Example: Named entity recognition. |
| **Many-to-Many ($T_x \neq T_y$)** | Encoder reads the full input, then decoder generates the output. Example: Machine translation. |
| **Many-to-One** | Sequence input → single output. Example: Sentiment classification (text → star rating). |
| **One-to-Many** | Single input (or none) → sequence output. Example: Music generation. |
| **Encoder-Decoder** | Architecture for $T_x \neq T_y$: encoder RNN reads input, decoder RNN generates output. |

### Language Modeling

| Term | Definition |
| :--- | :--- |
| **Language Model** | Estimates $P(y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle})$ — the probability of a sequence of words. Fundamental for speech recognition, machine translation, etc. |
| **Corpus** | A large body of text used as training data for a language model. |
| **Sampling** | Generating novel sequences by feeding each sampled word as input to the next time step. Uses `np.random.choice` on the softmax distribution. |
| **Character-Level Language Model** | Vocabulary = individual characters (a–z, 0–9, punctuation). No `<UNK>` problem, but much longer sequences → harder to capture long-range dependencies. More expensive to train. |
| **Word-Level Language Model** | Vocabulary = words. More common in practice. Better at capturing long-range dependencies. May encounter `<UNK>` tokens. |

### Vanishing/Exploding Gradients

| Term | Definition |
| :--- | :--- |
| **Vanishing Gradients** | In deep networks (or long RNNs), gradients decrease exponentially as they propagate backwards, making it hard for early layers/time steps to learn. The main problem for basic RNNs. |
| **Exploding Gradients** | Gradients increase exponentially — parameters blow up, NaN values appear. Easier to detect and solve than vanishing gradients. |
| **Gradient Clipping** | If the gradient norm exceeds a threshold, rescale it. A simple and robust solution for exploding gradients. |

### Gated Units

| Term | Definition |
| :--- | :--- |
| **GRU (Gated Recurrent Unit)** | A modified RNN unit with an **update gate** $\Gamma_u$ and a **relevance gate** $\Gamma_r$. The update gate decides whether to keep the old memory cell value or replace it with a candidate. Addresses vanishing gradients. [Cho et al., 2014; Chung et al., 2014] |
| **Memory Cell $c^{\langle t \rangle}$** | A value maintained across time steps that can "remember" information (e.g., singular vs. plural). In GRU: $c^{\langle t \rangle} = a^{\langle t \rangle}$. In LSTM: $c^{\langle t \rangle} \neq a^{\langle t \rangle}$. |
| **Update Gate $\Gamma_u$** | Controls whether the memory cell gets updated ($\Gamma_u \approx 1$) or preserved ($\Gamma_u \approx 0$). Computed via sigmoid → values near 0 or 1. |
| **Relevance Gate $\Gamma_r$** | In the full GRU, controls how relevant $c^{\langle t-1 \rangle}$ is for computing the candidate $\tilde{c}^{\langle t \rangle}$. |
| **LSTM (Long Short-Term Memory)** | More powerful/general than GRU. Has **three** gates: update ($\Gamma_u$), forget ($\Gamma_f$), and output ($\Gamma_o$). Separate cell state $c^{\langle t \rangle}$ and hidden state $a^{\langle t \rangle}$. [Hochreiter & Schmidhuber, 1997] |
| **Forget Gate $\Gamma_f$** | LSTM-specific gate that controls how much of the previous cell state $c^{\langle t-1 \rangle}$ to retain. Replaces the $(1 - \Gamma_u)$ term in GRU. |
| **Output Gate $\Gamma_o$** | LSTM-specific gate that controls how much of the cell state to expose as the hidden state $a^{\langle t \rangle}$. |
| **Peephole Connection** | An LSTM variant where gates also depend on $c^{\langle t-1 \rangle}$ (not just $a^{\langle t-1 \rangle}$ and $x^{\langle t \rangle}$). Element-wise: the $k$-th element of $c^{\langle t-1 \rangle}$ affects only the $k$-th gate element. |

### Bidirectional & Deep RNNs

| Term | Definition |
| :--- | :--- |
| **Bidirectional RNN (BRNN)** | Processes the sequence in both forward ($\overrightarrow{a}^{\langle t \rangle}$) and backward ($\overleftarrow{a}^{\langle t \rangle}$) directions. Predictions use information from the **entire** sequence. Disadvantage: needs the full sequence before making predictions. |
| **Deep RNN** | Multiple RNN layers stacked vertically. Notation: $a^{[l]\langle t \rangle}$ = activation at layer $l$, time $t$. Even 3 layers is considered deep for RNNs (due to temporal extent). Can stack deep non-recurrent layers on top of recurrent layers. |

---

## Lecture 1: Why Sequence Models?

### Detailed Lecture Summary
*   **Examples of sequence data:** *(Slides 1–2)*
    *   **Speech recognition:** Audio clip $x$ → text transcript $y$ (both sequences).
    *   **Music generation:** Input can be empty or a single integer → output is a sequence of notes.
    *   **Sentiment classification:** Text sequence $x$ → rating $y$ (input is a sequence, output is not).
    *   **DNA sequence analysis:** DNA string → label which parts correspond to proteins.
    *   **Machine translation:** Sentence in one language → sentence in another ($T_x \neq T_y$ possible).
    *   **Video activity recognition:** Sequence of frames → activity label.
    *   **Named entity recognition (NER):** Sentence → identify people, places, etc.
*   **Key observation:** Inputs and outputs can be different types — both sequences, only input, only output, or same/different lengths.

### Key Takeaways
1.  Sequence models apply to a wide range of problems: speech, NLP, music, DNA, video.
2.  $T_x$ and $T_y$ can be different; sometimes only one of them is a sequence.
3.  All can be framed as supervised learning with $(x, y)$ pairs.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Sequence Data** | Data where order matters: speech, text, DNA, video. | بيانات يهم فيها الترتيب: كلام، نص، DNA، فيديو. |
| **Variable Lengths** | $T_x$ and $T_y$ can differ. Not all problems have both as sequences. | $T_x$ و $T_y$ قد يختلفان. ليست كل المشاكل فيها كلاهما تسلسل. |
| **Supervised Learning** | All examples can be framed as labeled $(x, y)$ pairs. | جميع الأمثلة يمكن صياغتها كأزواج $(x, y)$ مصنّفة. |

---

## Lecture 2: Notation

### Detailed Lecture Summary
*   **Named Entity Recognition example:** *(Slides 3–5)*
    *   Input: "Harry Potter and Hermione Granger invented a new spell." (9 words)
    *   Output: $y = [1, 1, 0, 1, 1, 0, 0, 0, 0]$ — 1 for person name, 0 otherwise.
*   **Indexing notation:**
    *   $x^{\langle t \rangle}$ = $t$-th word. $y^{\langle t \rangle}$ = $t$-th output.
    *   $T_x$ = input length (9 here). $T_y$ = output length.
    *   For training example $i$: $x^{(i)\langle t \rangle}$, $T_x^{(i)}$ (different examples can have different lengths).
*   **Word representation — one-hot encoding:**
    *   Build a vocabulary of $|V|$ words (e.g., 10,000). Typical commercial: 30K–50K. Large: 1M+.
    *   Each word $\rightarrow$ one-hot vector of size $|V|$ with a 1 at the word's dictionary index.
    *   Example: "Harry" at index 4075 → $x^{\langle 1 \rangle}$ has 1 at position 4075, 0 everywhere else.
*   **Unknown words:** Words not in the vocabulary → replaced with `<UNK>` token.

### Key Takeaways
1.  $x^{\langle t \rangle}$, $y^{\langle t \rangle}$ index sequence positions; $T_x$, $T_y$ are sequence lengths.
2.  Words represented as one-hot vectors of vocabulary size.
3.  `<UNK>` token handles out-of-vocabulary words.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Sequence Indexing** | $x^{\langle t \rangle}$, $y^{\langle t \rangle}$, $T_x$, $T_y$. Per-example: $T_x^{(i)}$. | $x^{\langle t \rangle}$، $y^{\langle t \rangle}$، $T_x$، $T_y$. لكل مثال: $T_x^{(i)}$. |
| **One-Hot Encoding** | Word at index $k$ → vector with 1 at position $k$, 0 elsewhere. | الكلمة في الفهرس $k$ → متجه بـ 1 في الموقع $k$، 0 في الباقي. |
| **Vocabulary** | 10K (example), 30K–50K (typical), 1M+ (large). `<UNK>` for unknown words. | 10K (مثال)، 30K–50K (نموذجي)، +1M (كبير). `<UNK>` للكلمات غير المعروفة. |

---

## Lecture 3: Recurrent Neural Network Model

### Detailed Lecture Summary
*   **Why not a standard neural network?** *(Slide 6)*
    1.  **Variable-length** inputs/outputs across examples.
    2.  **No parameter sharing** across positions — learning "Harry" at position 1 doesn't help recognize "Harry" at position $t$. Also: enormous parameter count ($T_x \times |V|$ input layer).
*   **RNN architecture:** *(Slides 7–9)*
    *   Process the sequence left to right: at time $t$, input $x^{\langle t \rangle}$ and the previous hidden state $a^{\langle t-1 \rangle}$, produce output $\hat{y}^{\langle t \rangle}$.
    *   $a^{\langle 0 \rangle} = \vec{0}$ (most common initialization).
    *   **Parameters shared** across all time steps: $W_{aa}$, $W_{ax}$, $W_{ya}$ (with biases $b_a$, $b_y$).
*   **Forward propagation equations:**

$$a^{\langle t \rangle} = g\!\left(W_{aa}\, a^{\langle t-1 \rangle} + W_{ax}\, x^{\langle t \rangle} + b_a\right)$$

$$\hat{y}^{\langle t \rangle} = g\!\left(W_{ya}\, a^{\langle t \rangle} + b_y\right)$$

    *   Activation $g$ for hidden state: typically **tanh** (sometimes ReLU).
    *   Activation for output: depends on task — **sigmoid** (binary), **softmax** ($K$-class).
    *   Subscript convention: $W_{ax}$ means "multiplied by $x$-like quantity, computes $a$-like quantity."

*   **Simplified notation:**

$$a^{\langle t \rangle} = g\!\left(W_a \left[\,a^{\langle t-1 \rangle},\; x^{\langle t \rangle}\,\right] + b_a\right)$$

    *   $W_a = \left[W_{aa} \mid W_{ax}\right]$ (horizontal stack). $\left[a^{\langle t-1 \rangle};\; x^{\langle t \rangle}\right]$ (vertical stack).
    *   Example: if $a$ is 100-dim and $x$ is 10,000-dim → $W_a$ is $100 \times 10,100$.

$$\hat{y}^{\langle t \rangle} = g\!\left(W_y\, a^{\langle t \rangle} + b_y\right)$$

*   **Limitation — unidirectional:** $\hat{y}^{\langle 3 \rangle}$ only uses $x^{\langle 1 \rangle}, x^{\langle 2 \rangle}, x^{\langle 3 \rangle}$ — cannot see future context. Problem: "Teddy Roosevelt" vs. "Teddy bears" require future words to disambiguate. Addressed later by **bidirectional RNNs**.

### Key Takeaways
1.  RNN shares parameters across time steps — handles variable-length sequences and enables feature sharing.
2.  $a^{\langle t \rangle} = g(W_a[a^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_a)$; $\hat{y}^{\langle t \rangle} = g(W_y\, a^{\langle t \rangle} + b_y)$.
3.  Limitation: unidirectional RNN only sees past context, not future.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Why Not Standard NN** | Variable lengths; no parameter sharing across positions. | أطوال متغيرة؛ لا مشاركة معلمات عبر المواقع. |
| **RNN Equations** | $a^{\langle t \rangle} = g(W_a[a^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_a)$, $\hat{y}^{\langle t \rangle} = g(W_y a^{\langle t \rangle} + b_y)$. | $a^{\langle t \rangle} = g(W_a[a^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_a)$, $\hat{y}^{\langle t \rangle} = g(W_y a^{\langle t \rangle} + b_y)$. |
| **Parameter Sharing** | $W_a$, $b_a$, $W_y$, $b_y$ reused at every time step. | $W_a$, $b_a$, $W_y$, $b_y$ تُعاد استخدامها في كل خطوة زمنية. |
| **Unidirectional Limit** | Can only see past, not future context. BRNN fixes this. | يمكنه رؤية الماضي فقط، ليس السياق المستقبلي. BRNN يحل هذا. |

---

## Lecture 4: Backpropagation Through Time

### Detailed Lecture Summary
*   **Forward propagation:** Compute $a^{\langle 1 \rangle}, a^{\langle 2 \rangle}, \dots, a^{\langle T_x \rangle}$ left to right, then $\hat{y}^{\langle 1 \rangle}, \dots, \hat{y}^{\langle T_y \rangle}$. *(Slides 10–11)*
*   **Element-wise loss (cross-entropy):**

$$\mathcal{L}^{\langle t \rangle}(\hat{y}^{\langle t \rangle}, y^{\langle t \rangle}) = -y^{\langle t \rangle} \log \hat{y}^{\langle t \rangle} - (1 - y^{\langle t \rangle}) \log(1 - \hat{y}^{\langle t \rangle})$$

*   **Overall loss:**

$$\mathcal{L} = \sum_{t=1}^{T_x} \mathcal{L}^{\langle t \rangle}(\hat{y}^{\langle t \rangle}, y^{\langle t \rangle})$$

*   **Backpropagation through time (BPTT):** Gradients flow **right to left** (backwards in time) — the reverse of forward prop. Named because you're "going backwards in time."
*   All parameters ($W_a$, $b_a$, $W_y$, $b_y$) are shared, so gradients from all time steps accumulate.

### Key Takeaways
1.  Loss = sum of per-time-step cross-entropy losses.
2.  BPTT: back-propagate right to left through the unrolled RNN.
3.  Parameters are shared → gradients accumulate from all time steps.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Per-Step Loss** | $\mathcal{L}^{\langle t \rangle} = -y^{\langle t \rangle}\log\hat{y}^{\langle t \rangle} - (1-y^{\langle t \rangle})\log(1-\hat{y}^{\langle t \rangle})$. | $\mathcal{L}^{\langle t \rangle} = -y^{\langle t \rangle}\log\hat{y}^{\langle t \rangle} - (1-y^{\langle t \rangle})\log(1-\hat{y}^{\langle t \rangle})$. |
| **Total Loss** | $\mathcal{L} = \sum_{t=1}^{T_x} \mathcal{L}^{\langle t \rangle}$. | $\mathcal{L} = \sum_{t=1}^{T_x} \mathcal{L}^{\langle t \rangle}$. |
| **BPTT** | Gradients flow right to left. "Backpropagation through time." | التدرجات تتدفق من اليمين لليسار. "الانتشار العكسي عبر الزمن." |

---

## Lecture 5: Different Types of RNNs

### Detailed Lecture Summary
*   **RNN architecture taxonomy:** *(inspired by Andrej Karpathy's blog: "The Unreasonable Effectiveness of Recurrent Neural Networks")*
    *   **One-to-one:** Standard neural network. Input $x$ → output $y$. Not really an RNN.
    *   **One-to-many:** Single input → sequence output. Example: **music generation** (input = genre or first note → output = sequence of notes). Previous output fed as next input.
    *   **Many-to-one:** Sequence input → single output. Example: **sentiment classification** (movie review → 1–5 stars). RNN reads entire sequence, outputs at the last time step.
    *   **Many-to-many ($T_x = T_y$):** Sequence in → sequence out, same length. Example: **named entity recognition**.
    *   **Many-to-many ($T_x \neq T_y$):** **Encoder-decoder** architecture. Encoder reads the full input, decoder generates the output. Example: **machine translation** (French → English).
*   **Attention-based architectures** (Week 4) don't clearly fit one category.

### Key Takeaways
1.  Five RNN architecture types based on input/output sequence lengths.
2.  Encoder-decoder handles $T_x \neq T_y$ (machine translation).
3.  One-to-many: previous output becomes next input.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Many-to-Many ($T_x=T_y$)** | NER: same-length input/output sequences. | التعرّف على الكيانات: تسلسلات دخل/خرج بنفس الطول. |
| **Many-to-One** | Sentiment classification: text → rating. | تصنيف المشاعر: نص → تقييم. |
| **One-to-Many** | Music generation: note/genre → sequence of notes. | توليد الموسيقى: نوتة/نوع → تسلسل نوتات. |
| **Encoder-Decoder** | Machine translation: encoder reads input, decoder outputs translation. | الترجمة الآلية: المرمّز يقرأ الدخل، المفكّك يخرج الترجمة. |

---

## Lecture 6: Language Model and Sequence Generation

### Detailed Lecture Summary
*   **What is a language model?** *(Slide 14)*
    *   Estimates $P(y^{\langle 1 \rangle}, y^{\langle 2 \rangle}, \dots, y^{\langle T_y \rangle})$ — the probability of a sentence.
    *   Example: speech recognition disambiguates "the apple and **pair** salad" vs. "the apple and **pear** salad" using which sentence is more probable.

*   **Building a language model with an RNN:**
    *   **Training data:** Large corpus of text (tokenized into vocabulary indices).
    *   **Tokenization:** Map words to one-hot vectors. Add `<EOS>` token. Replace unknown words with `<UNK>`.
    *   **RNN architecture:** At time $t$, input $x^{\langle t \rangle} = y^{\langle t-1 \rangle}$ (previous true word), output $\hat{y}^{\langle t \rangle}$ = softmax over entire vocabulary → $P(\text{word} \mid y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$.
    *   At $t=1$: $x^{\langle 1 \rangle} = \vec{0}$, predict $P(y^{\langle 1 \rangle})$.
    *   At $t=2$: $x^{\langle 2 \rangle} = y^{\langle 1 \rangle}$ (the true first word), predict $P(y^{\langle 2 \rangle} \mid y^{\langle 1 \rangle})$.

*   **Loss function:** *(Slide 16)*
    *   Per-step: softmax cross-entropy:

$$\mathcal{L}^{\langle t \rangle} = -\sum_{i} y_i^{\langle t \rangle} \log \hat{y}_i^{\langle t \rangle}$$

    *   Total: $\mathcal{L} = \sum_{t=1}^{T_y} \mathcal{L}^{\langle t \rangle}$.

*   **Sentence probability via chain rule:**

$$P(y^{\langle 1 \rangle}, \dots, y^{\langle T_y \rangle}) = \prod_{t=1}^{T_y} P(y^{\langle t \rangle} \mid y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$$

### Key Takeaways
1.  Language model: $P(\text{sentence})$ via chain rule of conditional probabilities.
2.  RNN predicts next word given all previous words. Input at $t$ = true word at $t-1$.
3.  Loss: cross-entropy over vocabulary at each time step.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Language Model** | $P(y^{\langle 1 \rangle}, \dots, y^{\langle T \rangle}) = \prod_t P(y^{\langle t \rangle} \mid y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$. | $P(y^{\langle 1 \rangle}, \dots, y^{\langle T \rangle}) = \prod_t P(y^{\langle t \rangle} \mid y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$. |
| **Training** | $x^{\langle t \rangle} = y^{\langle t-1 \rangle}$. Softmax predicts next word. | $x^{\langle t \rangle} = y^{\langle t-1 \rangle}$. Softmax يتنبأ بالكلمة التالية. |
| **Loss** | Cross-entropy: $\mathcal{L} = -\sum_t \sum_i y_i^{\langle t \rangle}\log\hat{y}_i^{\langle t \rangle}$. | الإنتروبيا المتقاطعة: $\mathcal{L} = -\sum_t \sum_i y_i^{\langle t \rangle}\log\hat{y}_i^{\langle t \rangle}$. |

---

## Lecture 7: Sampling Novel Sequences

### Detailed Lecture Summary
*   **Sampling procedure:**
    1.  Set $x^{\langle 1 \rangle} = \vec{0}$, $a^{\langle 0 \rangle} = \vec{0}$.
    2.  Get softmax output $\hat{y}^{\langle 1 \rangle}$ — probability distribution over vocabulary.
    3.  **Sample** $\hat{y}^{\langle 1 \rangle}$ randomly using `np.random.choice` → get the first word.
    4.  Set $x^{\langle 2 \rangle} = \hat{y}^{\langle 1 \rangle}$ (the **sampled** word, not the true word).
    5.  Repeat: sample $\hat{y}^{\langle t \rangle}$, feed it as $x^{\langle t+1 \rangle}$.
    6.  **Stopping:** Either sample `<EOS>` token, or stop at a predefined max length (e.g., 20 or 100 words).
    *   If `<UNK>` is sampled, can reject and resample.

*   **Word-level vs. character-level language models:**
    *   **Word-level:** Vocabulary = words. Better at long-range dependencies. May produce `<UNK>`.
    *   **Character-level:** Vocabulary = characters (a–z, 0–9, punctuation). No `<UNK>` problem. But sequences are much longer → harder to train, expensive, weaker long-range dependencies.
    *   **Trend:** Word-level dominant, but character-level gaining use in specialized applications.

*   **Fun examples:** Models trained on news text generate news-like sentences. Trained on Shakespeare → Shakespeare-like text.

### Key Takeaways
1.  Sampling: feed each sampled word as the next input. Stop at `<EOS>` or max length.
2.  Word-level: practical default. Character-level: no `<UNK>`, but longer/harder to train.
3.  The quality of generated text reflects what the model learned about language structure.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Sampling** | Sample from softmax → feed sampled word as next input → repeat. | عيّنة من softmax → أدخل الكلمة المعيّنة كمدخل تالي → كرر. |
| **Stopping** | `<EOS>` token or max length. | رمز `<EOS>` أو طول أقصى. |
| **Word vs. Char Level** | Word: standard, better long-range. Char: no `<UNK>`, longer sequences. | كلمة: معياري، أفضل للمدى الطويل. حرف: لا `<UNK>`، تسلسلات أطول. |

---

## Lecture 8: Vanishing Gradients with RNNs

### Detailed Lecture Summary
*   **Long-range dependency problem:** *(Slide 20)*
    *   "The **cat**, which already ate … **was** full." vs. "The **cats** … **were** full."
    *   The verb (was/were) depends on a noun that may be many words earlier.
    *   Basic RNNs struggle: predictions are mainly influenced by **nearby** inputs, not distant ones.
*   **Vanishing gradients in RNNs:**
    *   An RNN processing 1,000 time steps is like a 1,000-layer deep network.
    *   Gradients from later time steps have difficulty propagating back to earlier ones.
    *   Result: the network can't learn long-range dependencies effectively.

$$\frac{\partial a^{\langle t \rangle}}{\partial a^{\langle t-k \rangle}} \propto \prod W_{aa} \quad \text{(repeated matrix multiplication → vanishes or explodes)}$$

*   **Exploding gradients:**
    *   Parameters blow up → NaN values.
    *   **Solution: gradient clipping** — if $\|\nabla\| >$ threshold, rescale to cap the norm.
    *   Easier to detect and fix than vanishing gradients.
*   **Vanishing gradients:** Much harder to solve → motivates GRU and LSTM (next lectures).

### Key Takeaways
1.  Basic RNNs have difficulty learning long-range dependencies due to vanishing gradients.
2.  Exploding gradients → gradient clipping (simple fix).
3.  Vanishing gradients → need gated architectures (GRU, LSTM).

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Vanishing Gradients** | Gradients shrink exponentially over many time steps → can't learn long-range dependencies. | التدرجات تتقلص أسياً عبر خطوات زمنية كثيرة → لا يمكن تعلم التبعيات بعيدة المدى. |
| **Exploding Gradients** | Gradients blow up → NaN. Fix: gradient clipping. | التدرجات تنفجر → NaN. الحل: قص التدرج. |
| **Gradient Clipping** | If $\|\nabla\| >$ threshold, rescale gradient vector. | إذا $\|\nabla\| >$ العتبة، أعد قياس متجه التدرج. |
| **Long-Range Example** | "The cat … was full" — verb depends on distant noun. | "The cat … was full" — الفعل يعتمد على اسم بعيد. |

---

## Lecture 9: Gated Recurrent Unit (GRU)

### Detailed Lecture Summary
*   **Motivation:** Remember singular/plural across many time steps ("the **cat** … **was**"). *(Slides 23)*
*   **Memory cell $c^{\langle t \rangle}$:** Stores a value to "remember" information. In GRU: $c^{\langle t \rangle} = a^{\langle t \rangle}$.

*   **Simplified GRU equations:**
    *   **Candidate value:**

$$\tilde{c}^{\langle t \rangle} = \tanh\!\left(W_c\left[c^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_c\right)$$

    *   **Update gate:**

$$\Gamma_u = \sigma\!\left(W_u\left[c^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_u\right)$$

    *   **Memory cell update:**

$$c^{\langle t \rangle} = \Gamma_u * \tilde{c}^{\langle t \rangle} + (1 - \Gamma_u) * c^{\langle t-1 \rangle}$$

    *   $*$ = element-wise multiplication.
    *   If $\Gamma_u \approx 1$: update cell with candidate. If $\Gamma_u \approx 0$: keep old value ($c^{\langle t \rangle} = c^{\langle t-1 \rangle}$).

*   **Full GRU — adds relevance gate $\Gamma_r$:**

$$\Gamma_r = \sigma\!\left(W_r\left[c^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_r\right)$$

$$\tilde{c}^{\langle t \rangle} = \tanh\!\left(W_c\left[\Gamma_r * c^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_c\right)$$

    *   $\Gamma_r$ controls how relevant the previous cell state is for computing the candidate.

*   **Why it addresses vanishing gradients:** When $\Gamma_u \approx 0$ (sigmoid output very close to 0), $c^{\langle t \rangle} \approx c^{\langle t-1 \rangle}$ — the cell value is preserved essentially unchanged across many time steps. No multiplicative degradation of the gradient.

*   **Vector-level operation:** If $c$ is 100D, $\Gamma_u$ is also 100D — each dimension independently decides whether to update or keep. Different bits can remember different things.

*   **References:** [Cho et al., 2014], [Chung et al., 2014].

### Key Takeaways
1.  GRU: update gate $\Gamma_u$ decides keep vs. replace memory cell. Relevance gate $\Gamma_r$ modulates previous state.
2.  $\Gamma_u \approx 0$ → preserve old value perfectly → solves vanishing gradient for that dimension.
3.  Element-wise gates: each dimension of the hidden state independently decides to update or keep.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Memory Cell** | $c^{\langle t \rangle} = a^{\langle t \rangle}$ in GRU. Stores information across time. | $c^{\langle t \rangle} = a^{\langle t \rangle}$ في GRU. يخزن معلومات عبر الزمن. |
| **Update Gate** | $\Gamma_u = \sigma(W_u[c^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_u)$. Near 0 → keep; near 1 → update. | $\Gamma_u = \sigma(W_u[c^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_u)$. قريب من 0 → احتفظ؛ قريب من 1 → حدّث. |
| **Relevance Gate** | $\Gamma_r$: how relevant is $c^{\langle t-1 \rangle}$ for computing $\tilde{c}^{\langle t \rangle}$. | $\Gamma_r$: مدى ملاءمة $c^{\langle t-1 \rangle}$ لحساب $\tilde{c}^{\langle t \rangle}$. |
| **Cell Update** | $c^{\langle t \rangle} = \Gamma_u * \tilde{c}^{\langle t \rangle} + (1-\Gamma_u) * c^{\langle t-1 \rangle}$. | $c^{\langle t \rangle} = \Gamma_u * \tilde{c}^{\langle t \rangle} + (1-\Gamma_u) * c^{\langle t-1 \rangle}$. |
| **Vanishing Gradient Fix** | $\Gamma_u \approx 0$ → $c^{\langle t \rangle} \approx c^{\langle t-1 \rangle}$: value preserved perfectly. | $\Gamma_u \approx 0$ → $c^{\langle t \rangle} \approx c^{\langle t-1 \rangle}$: القيمة محفوظة تماماً. |

---

## Lecture 10: Long Short-Term Memory (LSTM)

### Detailed Lecture Summary
*   **LSTM vs. GRU:** *(Slide 25)*
    *   LSTM is more powerful/general. Has **three** gates (vs. GRU's two).
    *   Key difference: $a^{\langle t \rangle} \neq c^{\langle t \rangle}$ in LSTM.
    *   [Hochreiter & Schmidhuber, 1997] — seminal paper.

*   **LSTM equations:**
    *   **Candidate value:**

$$\tilde{c}^{\langle t \rangle} = \tanh\!\left(W_c\left[a^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_c\right)$$

    *   **Update gate:**

$$\Gamma_u = \sigma\!\left(W_u\left[a^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_u\right)$$

    *   **Forget gate:**

$$\Gamma_f = \sigma\!\left(W_f\left[a^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_f\right)$$

    *   **Output gate:**

$$\Gamma_o = \sigma\!\left(W_o\left[a^{\langle t-1 \rangle},\; x^{\langle t \rangle}\right] + b_o\right)$$

    *   **Cell state update:**

$$c^{\langle t \rangle} = \Gamma_u * \tilde{c}^{\langle t \rangle} + \Gamma_f * c^{\langle t-1 \rangle}$$

    *   **Hidden state:**

$$a^{\langle t \rangle} = \Gamma_o * \tanh(c^{\langle t \rangle})$$

*   **Key differences from GRU:**
    *   **Separate forget gate $\Gamma_f$** instead of $(1 - \Gamma_u)$ — the cell can both add new info and retain old info independently.
    *   **Output gate $\Gamma_o$** controls how much of $c^{\langle t \rangle}$ is exposed as $a^{\langle t \rangle}$.
    *   **$a^{\langle t \rangle} \neq c^{\langle t \rangle}$** — cell state flows through with minimal modification (the "highway" at the top of LSTM diagrams).

*   **Peephole connection (variant):** Gates also depend on $c^{\langle t-1 \rangle}$. Element-wise: $k$-th element of $c^{\langle t-1 \rangle}$ affects only $k$-th gate element.

*   **GRU vs. LSTM — when to use:**
    *   **GRU:** Simpler (2 gates), faster, scales to bigger models. Gaining momentum.
    *   **LSTM:** More powerful/flexible (3 gates). Historically more proven — **default first choice**.
    *   No universally superior algorithm — problem-dependent.

### Key Takeaways
1.  LSTM: 3 gates (update, forget, output). $c^{\langle t \rangle}$ and $a^{\langle t \rangle}$ are separate.
2.  $c^{\langle t \rangle} = \Gamma_u * \tilde{c}^{\langle t \rangle} + \Gamma_f * c^{\langle t-1 \rangle}$ — separate update and forget.
3.  $a^{\langle t \rangle} = \Gamma_o * \tanh(c^{\langle t \rangle})$ — output gate controls exposure.
4.  LSTM = default first choice. GRU = simpler alternative.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Three Gates** | Update $\Gamma_u$, Forget $\Gamma_f$, Output $\Gamma_o$. All sigmoid-based. | تحديث $\Gamma_u$، نسيان $\Gamma_f$، خرج $\Gamma_o$. جميعها بالسيجمويد. |
| **Cell Update** | $c^{\langle t \rangle} = \Gamma_u * \tilde{c}^{\langle t \rangle} + \Gamma_f * c^{\langle t-1 \rangle}$. | $c^{\langle t \rangle} = \Gamma_u * \tilde{c}^{\langle t \rangle} + \Gamma_f * c^{\langle t-1 \rangle}$. |
| **Hidden State** | $a^{\langle t \rangle} = \Gamma_o * \tanh(c^{\langle t \rangle})$. In GRU: $a^{\langle t \rangle} = c^{\langle t \rangle}$. | $a^{\langle t \rangle} = \Gamma_o * \tanh(c^{\langle t \rangle})$. في GRU: $a^{\langle t \rangle} = c^{\langle t \rangle}$. |
| **Peephole** | Gates depend on $c^{\langle t-1 \rangle}$ too. Element-wise connection. | البوابات تعتمد على $c^{\langle t-1 \rangle}$ أيضاً. اتصال عنصري. |
| **GRU vs. LSTM** | GRU: simpler, faster. LSTM: more powerful, default choice. | GRU: أبسط، أسرع. LSTM: أقوى، الخيار الافتراضي. |

---

## Lecture 11: Bidirectional RNN

### Detailed Lecture Summary
*   **Problem:** Unidirectional RNN can't disambiguate "**Teddy** Roosevelt" vs. "**Teddy** bears" — needs future context. *(Slide 28)*
*   **BRNN architecture:**
    *   **Forward pass:** Compute $\overrightarrow{a}^{\langle 1 \rangle}, \overrightarrow{a}^{\langle 2 \rangle}, \dots, \overrightarrow{a}^{\langle T \rangle}$ left to right.
    *   **Backward pass:** Compute $\overleftarrow{a}^{\langle T \rangle}, \overleftarrow{a}^{\langle T-1 \rangle}, \dots, \overleftarrow{a}^{\langle 1 \rangle}$ right to left.
    *   **Note:** Both are forward propagation (not backprop!) — just in opposite directions.
    *   **Prediction:**

$$\hat{y}^{\langle t \rangle} = g\!\left(W_y\left[\overrightarrow{a}^{\langle t \rangle},\; \overleftarrow{a}^{\langle t \rangle}\right] + b_y\right)$$

    *   Each prediction has access to information from the **entire** sequence.

*   **Blocks can be:** Standard RNN, GRU, or LSTM. **Bidirectional LSTM** is a common default for NLP tasks.

*   **Disadvantage:** Need the **entire** sequence before making any prediction — not ideal for real-time applications (e.g., streaming speech recognition).

### Key Takeaways
1.  BRNN: forward + backward passes → each prediction sees the full sequence.
2.  $\hat{y}^{\langle t \rangle}$ depends on both $\overrightarrow{a}^{\langle t \rangle}$ and $\overleftarrow{a}^{\langle t \rangle}$.
3.  Bidirectional LSTM = strong default for NLP. Needs full sequence upfront.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Forward + Backward** | $\overrightarrow{a}^{\langle t \rangle}$ (left→right) + $\overleftarrow{a}^{\langle t \rangle}$ (right→left). Both are forward prop. | $\overrightarrow{a}^{\langle t \rangle}$ (يسار→يمين) + $\overleftarrow{a}^{\langle t \rangle}$ (يمين→يسار). كلاهما انتشار أمامي. |
| **Prediction** | $\hat{y}^{\langle t \rangle} = g(W_y[\overrightarrow{a}^{\langle t \rangle}, \overleftarrow{a}^{\langle t \rangle}] + b_y)$. | $\hat{y}^{\langle t \rangle} = g(W_y[\overrightarrow{a}^{\langle t \rangle}, \overleftarrow{a}^{\langle t \rangle}] + b_y)$. |
| **Default for NLP** | Bidirectional LSTM. Needs entire sentence first. | LSTM ثنائي الاتجاه. يحتاج الجملة كاملة أولاً. |
| **Limitation** | Can't do real-time prediction — needs full sequence. | لا يمكن التنبؤ بالوقت الحقيقي — يحتاج التسلسل الكامل. |

---

## Lecture 12: Deep RNNs

### Detailed Lecture Summary
*   **Stacking RNN layers:** *(Slide 29)*
    *   Notation: $a^{[l]\langle t \rangle}$ = activation at layer $l$, time $t$.
    *   Computation:

$$a^{[l]\langle t \rangle} = g\!\left(W_a^{[l]}\left[a^{[l]\langle t-1 \rangle},\; a^{[l-1]\langle t \rangle}\right] + b_a^{[l]}\right)$$

    *   Each layer has its own parameters $W_a^{[l]}$, $b_a^{[l]}$.
    *   Input from two sources: (1) same layer, previous time step $a^{[l]\langle t-1 \rangle}$, (2) previous layer, same time step $a^{[l-1]\langle t \rangle}$.

*   **Depth consideration:**
    *   Standard NNs: 100+ layers common.
    *   Deep RNNs: **3 layers is already quite deep** — the temporal dimension already makes the network very large.
    *   Common variant: 2–3 recurrent layers, then stack **deep non-recurrent** (fully connected) layers on top before the output.

*   **Blocks:** Can be standard RNN, GRU, or LSTM. Can also build deep bidirectional RNNs.

### Key Takeaways
1.  Deep RNN: stack multiple recurrent layers. $a^{[l]\langle t \rangle}$ gets input from left (time) and below (layer).
2.  3 recurrent layers is typical — RNNs are already deep due to time dimension.
3.  Common: recurrent layers + deep FC layers on top.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Notation** | $a^{[l]\langle t \rangle}$: layer $l$, time $t$. | $a^{[l]\langle t \rangle}$: الطبقة $l$، الزمن $t$. |
| **Computation** | $a^{[l]\langle t \rangle} = g(W_a^{[l]}[a^{[l]\langle t-1 \rangle}, a^{[l-1]\langle t \rangle}] + b_a^{[l]})$. | $a^{[l]\langle t \rangle} = g(W_a^{[l]}[a^{[l]\langle t-1 \rangle}, a^{[l-1]\langle t \rangle}] + b_a^{[l]})$. |
| **Typical Depth** | 3 recurrent layers is deep. Can add FC layers on top. | 3 طبقات تكرارية تعتبر عميقة. يمكن إضافة طبقات FC فوقها. |
| **Block Types** | Standard RNN, GRU, LSTM. Can also be bidirectional. | RNN قياسي، GRU، LSTM. يمكن أن تكون ثنائية الاتجاه. |

---

# Overall Summary

## Course 5, Week 1 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | Why Sequence Models? | Sequences everywhere: speech, NLP, DNA, video. $T_x$ and $T_y$ can differ. |
| 2 | Notation | $x^{\langle t \rangle}$, $y^{\langle t \rangle}$, $T_x$, $T_y$. One-hot encoding. Vocabulary + `<UNK>`. |
| 3 | RNN Model | $a^{\langle t \rangle} = g(W_a[a^{\langle t-1 \rangle}, x^{\langle t \rangle}] + b_a)$. Shared params. Unidirectional limitation. |
| 4 | BPTT | Loss = $\sum_t \mathcal{L}^{\langle t \rangle}$. Gradients flow right→left (backwards in time). |
| 5 | Different Types of RNNs | 1:1, 1:many, many:1, many:many ($T_x=T_y$), encoder-decoder ($T_x \neq T_y$). |
| 6 | Language Model | $P(\text{sentence}) = \prod_t P(y^{\langle t \rangle} \mid y^{\langle 1 \rangle}, \dots, y^{\langle t-1 \rangle})$. RNN predicts next word. |
| 7 | Sampling Sequences | Sample from softmax → feed as next input → repeat until `<EOS>` or max length. |
| 8 | Vanishing Gradients | Basic RNN can't learn long-range dependencies. Exploding → gradient clipping. Vanishing → GRU/LSTM. |
| 9 | GRU | Update gate $\Gamma_u$ + relevance gate $\Gamma_r$. $c^{\langle t \rangle} = \Gamma_u * \tilde{c} + (1-\Gamma_u)*c^{\langle t-1 \rangle}$. Simpler than LSTM. |
| 10 | LSTM | 3 gates: update, forget, output. $c^{\langle t \rangle} = \Gamma_u * \tilde{c} + \Gamma_f * c^{\langle t-1 \rangle}$. $a^{\langle t \rangle} = \Gamma_o * \tanh(c^{\langle t \rangle})$. Default choice. |
| 11 | Bidirectional RNN | Forward + backward passes → full sequence context. BRNN + LSTM = NLP default. Needs entire sequence. |
| 12 | Deep RNNs | Stack layers: $a^{[l]\langle t \rangle}$. 3 recurrent layers is deep. Can add FC layers on top. |