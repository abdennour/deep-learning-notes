# Deep Learning Specialization — Course 5, Week 2: NLP and Word Embeddings

## Key Terminology Glossary

> Quick-reference definitions for every specialized term introduced or assumed in this week. Terms are grouped by topic and ordered by first appearance.

### Word Representations

| Term | Definition |
| :--- | :--- |
| **One-Hot Encoding** | Representing a word as a $|V|$-dimensional vector with a single 1 at the word's dictionary index and 0 everywhere else. Weakness: $O_i^T O_j = 0$ for any two distinct words — no notion of similarity. |
| **Word Embedding** | A dense, low-dimensional (e.g., 300-D) vector representing a word. Captures semantic similarity: words with similar meanings have similar vectors. Also called a **featurized representation**. |
| **Embedding Vector $e_w$** | The specific embedding for word $w$. Notation: $e_{5391}$ = embedding for the word at index 5391 in the vocabulary. |
| **Embedding Matrix $E$** | A $d \times |V|$ matrix (e.g., $300 \times 10{,}000$) whose columns are the embedding vectors for all words. $e_w = E \cdot o_w$. |
| **t-SNE** | A nonlinear dimensionality reduction algorithm (van der Maaten & Hinton, 2008) used to visualize high-dimensional embeddings in 2D. Parallelogram analogy relationships may not survive the nonlinear mapping. |

### Transfer Learning & Analogies

| Term | Definition |
| :--- | :--- |
| **Transfer Learning** | Train embeddings on a large unlabeled corpus (1B–100B words), then use them in a downstream task with a smaller labeled dataset. Optionally fine-tune if the labeled set is large. |
| **Analogy Reasoning** | Using vector arithmetic: $e_{\text{man}} - e_{\text{woman}} \approx e_{\text{king}} - e_{\text{queen}}$. Find $w$ maximizing $\text{sim}(e_w,\; e_{\text{king}} - e_{\text{man}} + e_{\text{woman}})$. [Mikolov et al.] |
| **Cosine Similarity** | $\text{sim}(u, v) = \dfrac{u^T v}{\|u\|\;\|v\|}$. Measures the cosine of the angle between two vectors. Most common similarity function for word embeddings. |

### Learning Algorithms

| Term | Definition |
| :--- | :--- |
| **Neural Language Model** | Network predicting next word given context (e.g., last 4 words). Learning this task produces good embeddings as a side effect. [Bengio et al., 2003] |
| **Word2Vec** | Umbrella term for two models: **Skip-Gram** and **CBOW** (Continuous Bag of Words). [Mikolov et al., 2013] |
| **Skip-Gram** | Given a randomly chosen context word $c$, predict a randomly chosen target word $t$ within a $\pm k$ window. Learns the embedding matrix $E$ and softmax parameters $\theta_t$. |
| **CBOW** | Uses surrounding context words to predict the middle word. Complementary to Skip-Gram. |
| **Hierarchical Softmax** | Tree-structured binary classifier replacing the full $|V|$-way softmax. Cost $O(\log |V|)$ instead of $O(|V|)$. Common words near root, rare words deeper. |
| **Negative Sampling** | Replaces softmax with $K$ binary logistic classifiers. One positive pair $(c, t)$ + $K$ randomly sampled negative pairs. Much faster than full softmax. [Mikolov et al., 2013] |
| **GloVe (Global Vectors)** | Learns embeddings by minimizing a weighted squared error on the log co-occurrence matrix. $J = \sum_{i,j} f(X_{ij})\left(\theta_i^T e_j + b_i + b_j' - \log X_{ij}\right)^2$. [Pennington, Socher, & Manning, 2014] |

### Applications

| Term | Definition |
| :--- | :--- |
| **Sentiment Classification** | Mapping a text input to a rating (e.g., 1–5 stars). Simple model: average embeddings → softmax. Better model: RNN → softmax. |
| **Debiasing** | Removing undesirable bias (gender, ethnicity, etc.) from word embeddings. Three steps: (1) identify bias direction, (2) neutralize non-definitional words, (3) equalize definitional pairs. [Bolukbasi et al., 2016] |

---

## Lecture 1: Word Representation

### Detailed Lecture Summary
*   **One-hot vectors — limitations:** *(Slides 1–2)*
    *   All words are equidistant: $O_i^T O_j = 0$ for $i \neq j$.
    *   Learning that "orange juice" is common doesn't help the model predict "apple juice" — the two vectors share no similarity.
*   **Featurized representation (word embeddings):** *(Slide 3)*
    *   Each word → a dense vector of, say, 300 features (gender, royalty, age, food, size, …).
    *   Notation: $e_w$ or $E_{5391}$ for the word at index 5391.
    *   Orange and apple will have very similar feature vectors → model generalizes.
*   **Learned features are not human-interpretable** — the actual axes are rotated / mixed combinations of semantic features.
*   **Visualization with t-SNE:** *(Slide 4)*
    *   Maps 300-D embeddings → 2-D. Similar words cluster together (fruits, royalty, numbers, animals).
    *   t-SNE is a nonlinear mapping — parallelogram relationships (analogies) may not survive it.
*   **Terminology:** The word "embedding" comes from the idea of embedding a word into a continuous vector space.

### Key Takeaways
1.  One-hot vectors have zero similarity between any two words — unable to generalize.
2.  Word embeddings (dense ~300-D vectors) capture semantic similarity.
3.  t-SNE is useful for visualization but distorts geometric relationships.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **One-Hot Weakness** | $O_i^T O_j = 0$: all words equidistant. | $O_i^T O_j = 0$: جميع الكلمات متساوية البعد. |
| **Word Embedding** | Dense ~300-D vector. Similar words → similar vectors. | متجه كثيف ~300 بعد. كلمات متشابهة → متجهات متشابهة. |
| **t-SNE** | Nonlinear 300-D → 2-D visualization. Clusters similar words. | تحويل لاخطي من 300 بعد → 2 بعد. يجمّع الكلمات المتشابهة. |

---

## Lecture 2: Using Word Embeddings

### Detailed Lecture Summary
*   **Transfer learning workflow:** *(Slides 5–6)*
    1.  **Learn** embeddings from a large text corpus (1B–100B words), or download pre-trained embeddings.
    2.  **Transfer** to a new task with a smaller labeled dataset (e.g., NER with ~100K words). Use the 300-D embedding instead of 10,000-D one-hot vectors.
    3.  **Optionally fine-tune** embeddings if the labeled dataset is large enough.
*   **NER example:**
    *   "Sally Johnson is an **orange farmer**" → model learns Sally Johnson = person.
    *   Transfer: "Robert Lin is a **durian cultivator**" — even though "durian" and "cultivator" weren't in the NER training set, the embedding (trained on unlabeled text) knows durian ≈ orange, cultivator ≈ farmer.
*   **Where transfer learning helps most:** Tasks with small labeled datasets (NER, text summarization, co-reference resolution, parsing). Less useful when the task itself has abundant data (language modeling, machine translation at scale).
*   **Relationship to face encoding:** Similar concept to Siamese networks (128-D face encoding). Difference: face recognition encodes *any* new image, while word embeddings learn a fixed vocabulary.

### Key Takeaways
1.  Embeddings transfer knowledge from huge unlabeled text to small labeled tasks.
2.  Biggest impact when labeled data is scarce.
3.  Encoding ≈ Embedding conceptually; key difference is fixed vocabulary vs. open-ended input.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Transfer Learning** | Train on 1B+ words → transfer to task with ~100K labeled words. | تدرب على +1B كلمة → انقل لمهمة بـ ~100K كلمة مصنّفة. |
| **Fine-Tuning** | Only worthwhile if labeled data is large. | يستحق فقط إذا كانت البيانات المصنّفة كبيرة. |
| **Best For** | NER, parsing, summarization — small labeled sets. | التعرّف على الكيانات، التحليل، التلخيص — مجموعات مصنّفة صغيرة. |

---

## Lecture 3: Properties of Word Embeddings

### Detailed Lecture Summary
*   **Analogy reasoning:** *(Slides 8–10)*
    *   $e_{\text{man}} - e_{\text{woman}} \approx \begin{bmatrix} -2 \\ 0 \\ 0 \\ 0 \end{bmatrix} \approx e_{\text{king}} - e_{\text{queen}}$ — the dominant difference is gender.
    *   Algorithm: find $w$ that maximizes:

$$\text{sim}(e_w,\; e_{\text{king}} - e_{\text{man}} + e_{\text{woman}})$$

    *   Accuracy: 30%–75% on analogy tasks (exact word match required). [Mikolov, Yih, & Zweig]
*   **Cosine similarity:** *(Slide 10)*

$$\text{sim}(u, v) = \frac{u^T v}{\|u\|\;\|v\|} = \cos(\phi)$$

    *   $\cos(\phi) = 1$ when identical direction, $0$ when orthogonal, $-1$ when opposite.
    *   Alternative: Euclidean distance $\|u - v\|^2$ (measures *dis*similarity).
*   **Generality of learned analogies:**
    *   Man:Woman :: Boy:Girl (gender)
    *   Ottawa:Canada :: Nairobi:Kenya (capital–country)
    *   Big:Bigger :: Tall:Taller (comparative form)
    *   Yen:Japan :: Ruble:Russia (currency–country)
*   **t-SNE caveat:** Analogy parallelogram relationships hold in the original 300-D space, not necessarily after the nonlinear t-SNE mapping.

### Key Takeaways
1.  $e_{\text{king}} - e_{\text{man}} + e_{\text{woman}} \approx e_{\text{queen}}$ — vector arithmetic captures analogies.
2.  Cosine similarity is the standard measure for word embedding similarity.
3.  Embeddings learn many types of analogies (gender, geography, grammar, currency) from raw text alone.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Analogy** | $e_{\text{king}} - e_{\text{man}} + e_{\text{woman}} \approx e_{\text{queen}}$. | $e_{\text{king}} - e_{\text{man}} + e_{\text{woman}} \approx e_{\text{queen}}$. |
| **Cosine Similarity** | $\text{sim}(u,v) = \frac{u^Tv}{\|u\|\|v\|}$. 1 = identical, 0 = orthogonal. | $\text{sim}(u,v) = \frac{u^Tv}{\|u\|\|v\|}$. 1 = متطابق، 0 = متعامد. |
| **Accuracy** | 30%–75% on analogy benchmarks (exact word match). | 30%–75% على اختبارات القياس (مطابقة كلمة تامة). |

---

## Lecture 4: Embedding Matrix

### Detailed Lecture Summary
*   **Embedding matrix $E$:** *(Slide 11)*
    *   Dimensions: $300 \times 10{,}000$ (embedding dimension × vocabulary size).
    *   Column $j$ of $E$ = embedding vector for the $j$-th word.
*   **Lookup via matrix multiplication:**

$$e_w = E \cdot o_w$$

    *   $o_w$ = one-hot vector for word $w$ (10,000 × 1). Result: 300 × 1.
    *   The multiplication simply selects the $w$-th column of $E$.
*   **In practice,** specialized lookup functions (not explicit matrix–vector multiplication) are used for efficiency.

### Key Takeaways
1.  $E$ is learned: $300 \times |V|$ matrix. Its columns are the word embeddings.
2.  $e_w = E \cdot o_w$ selects the correct column.
3.  In practice, use an embedding lookup layer (not full matmul).

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **$E$ Matrix** | $300 \times |V|$. Columns = word embeddings. | $300 \times |V|$. الأعمدة = تضمينات الكلمات. |
| **Lookup** | $e_w = E \cdot o_w$: selects column $w$. | $e_w = E \cdot o_w$: يختار العمود $w$. |
| **Implementation** | Use embedding lookup, not explicit matmul. | استخدم بحث التضمين، وليس ضرب المصفوفات الصريح. |

---

## Lecture 5: Learning Word Embeddings

### Detailed Lecture Summary
*   **Neural language model [Bengio et al., 2003]:** *(Slide 12)*
    *   Input: last $n$ words (e.g., $n = 4$) → look up embeddings → concatenate → hidden layer → softmax over $|V|$.
    *   Fixed window: handles any sentence length. Input size = $n \times d$ (e.g., $4 \times 300 = 1200$).
    *   Parameters: embedding matrix $E$ (shared across positions), hidden weights $W_1, b_1$, softmax weights $W_2, b_2$.
    *   By the training objective (predict next word), the model is forced to learn similar embeddings for similar words (orange ≈ apple).
*   **Context variations for learning embeddings:** *(Slide 13)*
    *   Last $n$ words (natural for language modeling).
    *   Left **and** right $n$ words (predict middle word).
    *   Last 1 word.
    *   **Nearby 1 word** → this is the idea behind the **Skip-Gram** model (next lecture).
*   **Key insight:** If the goal is specifically to learn good embeddings (not to build a language model), many different context definitions work well.

### Key Takeaways
1.  Neural language model: predict next word → learn embeddings as a side effect.
2.  Same $E$ matrix shared across all positions in the context window.
3.  Simpler contexts (even a single nearby word) can produce excellent embeddings.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Neural LM** | Context $n$ words → concat embeddings → hidden → softmax over $|V|$. | سياق $n$ كلمة → ضم التضمينات → مخفية → softmax على $|V|$. |
| **Parameters** | $E$ (shared), $W_1$, $b_1$, $W_2$, $b_2$. | $E$ (مشتركة)، $W_1$، $b_1$، $W_2$، $b_2$. |
| **Context Choices** | Last $n$, left+right $n$, last 1, nearby 1 (skip-gram). | آخر $n$، يسار+يمين $n$، آخر 1، مجاورة 1 (skip-gram). |

---

## Lecture 6: Word2Vec (Skip-Gram)

### Detailed Lecture Summary
*   **Skip-Gram model [Mikolov et al., 2013]:** *(Slides 14–15)*
    *   Randomly pick a **context** word $c$, then randomly pick a **target** word $t$ within a $\pm k$ window.
    *   Model: $o_c \to E \to e_c \to \text{softmax} \to \hat{y}$.

*   **Softmax:**

$$P(t \mid c) = \frac{\exp\!\left(\theta_t^T\, e_c\right)}{\displaystyle\sum_{j=1}^{|V|} \exp\!\left(\theta_j^T\, e_c\right)}$$

    *   $\theta_t$ = parameter vector associated with output word $t$.
*   **Loss (cross-entropy):**

$$\mathcal{L} = -\sum_{i=1}^{|V|} y_i \log \hat{y}_i$$

*   **Computational problem:** The denominator sums over all $|V|$ words — very expensive.
*   **Solution 1 — Hierarchical Softmax:** *(Slide 15)*
    *   Binary tree: each node = logistic classifier. Cost $O(\log |V|)$ per word.
    *   Common words near root; rare words (e.g., "durian") deeper in tree.
*   **Context sampling heuristic:** Don't sample uniformly (too many "the", "of", "a"). Use heuristics to balance common and rare words.

### Key Takeaways
1.  Skip-Gram: pick context $c$, predict target $t$ in a $\pm k$ window.
2.  Softmax denominator is $O(|V|)$ — too slow. Hierarchical softmax: $O(\log |V|)$.
3.  Non-uniform context sampling ensures rare words get enough updates.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Skip-Gram** | Context $c$ → predict target $t$ in $\pm k$ window. | سياق $c$ → تنبؤ هدف $t$ في نافذة $\pm k$. |
| **Softmax** | $P(t \mid c) = \frac{\exp(\theta_t^T e_c)}{\sum_j \exp(\theta_j^T e_c)}$. | $P(t \mid c) = \frac{\exp(\theta_t^T e_c)}{\sum_j \exp(\theta_j^T e_c)}$. |
| **Hierarchical Softmax** | Binary tree → $O(\log |V|)$. Common words near root. | شجرة ثنائية → $O(\log |V|)$. الكلمات الشائعة قرب الجذر. |

---

## Lecture 7: Negative Sampling

### Detailed Lecture Summary
*   **Idea [Mikolov et al., 2013]:** *(Slide 16)*
    *   Create a binary classification dataset:
        *   **Positive** $(c, t, 1)$: real context–target pair (e.g., orange → juice).
        *   **Negative** $(c, t', 0)$: context + $K$ randomly sampled words (e.g., orange → king, book, the, of).
    *   Even if a randomly drawn word actually appears near the context word, label it 0 anyway.
*   **Model:**

$$P(y=1 \mid c, t) = \sigma\!\left(\theta_t^T\, e_c\right)$$

    *   Instead of one $|V|$-way softmax, you have $|V|$ independent binary logistic classifiers, but **only train $K+1$** on each iteration (1 positive + $K$ negatives).
*   **Choosing $K$:**
    *   Small datasets: $K = 5$–$20$.
    *   Large datasets: $K = 2$–$5$.
*   **Sampling distribution for negatives:**

$$P(w_i) = \frac{f(w_i)^{3/4}}{\displaystyle\sum_j f(w_j)^{3/4}}$$

    *   $f(w_i)$ = observed frequency. The $\frac{3}{4}$ exponent is a heuristic between uniform ($\frac{1}{|V|}$) and empirical frequencies.

### Key Takeaways
1.  Replace $|V|$-way softmax with $K+1$ binary classifiers per iteration — much cheaper.
2.  $P(y=1 \mid c,t) = \sigma(\theta_t^T e_c)$.
3.  Sample negatives ∝ $f(w)^{3/4}$ — balances common and rare words.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Positive/Negative** | 1 real pair + $K$ random negatives per iteration. | زوج حقيقي 1 + $K$ سلبيات عشوائية لكل تكرار. |
| **Model** | $P(y=1 \mid c,t) = \sigma(\theta_t^T e_c)$. | $P(y=1 \mid c,t) = \sigma(\theta_t^T e_c)$. |
| **$K$ Values** | 5–20 (small data), 2–5 (large data). | 5–20 (بيانات صغيرة)، 2–5 (بيانات كبيرة). |
| **Sampling** | $P(w) \propto f(w)^{3/4}$. Heuristic between uniform and empirical. | $P(w) \propto f(w)^{3/4}$. وسط بين المنتظم والتجريبي. |

---

## Lecture 8: GloVe Word Vectors

### Detailed Lecture Summary
*   **Co-occurrence matrix:** *(Slides 18–19)*
    *   $X_{ij}$ = number of times word $i$ appears in the context of word $j$ (within $\pm k$ words).
    *   If context is symmetric ($\pm k$ window), $X_{ij} = X_{ji}$.
*   **GloVe objective [Pennington, Socher, & Manning, 2014]:**

$$J = \sum_{i=1}^{|V|}\sum_{j=1}^{|V|} f(X_{ij})\left(\theta_i^T e_j + b_i + b_j' - \log X_{ij}\right)^2$$

    *   $f(X_{ij}) = 0$ when $X_{ij} = 0$ (convention: $0 \log 0 = 0$). Skips word pairs that never co-occur.
    *   $f$ also serves as a weighting function: gives less weight to very frequent stop words, but doesn't ignore rare words like "durian."
*   **Symmetry:** $\theta_i$ and $e_j$ play symmetric roles. Final embedding: $e_w^{\text{final}} = \frac{e_w + \theta_w}{2}$.
*   **Non-interpretable axes:** *(Slide 20)*
    *   The learned axes are arbitrary linear combinations of semantic features (gender, royalty, age, …).
    *   Formally: replacing $\theta_i^T e_j$ with $(\theta_i^T A^T)(A^{-T} e_j)$ yields the same objective.
    *   Despite this, parallelogram analogy relationships still hold.

### Key Takeaways
1.  GloVe: minimize weighted squared error on log co-occurrences.
2.  $f(X_{ij})$ handles zeros and balances frequent vs. rare words.
3.  Final embedding = average of $e_w$ and $\theta_w$ (symmetric roles).

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **$X_{ij}$** | Co-occurrence count of words $i$ and $j$ within $\pm k$ window. | عدد التواجد المشترك للكلمتين $i$ و $j$ في نافذة $\pm k$. |
| **GloVe Objective** | $J = \sum_{i,j} f(X_{ij})(\theta_i^T e_j + b_i + b_j' - \log X_{ij})^2$. | $J = \sum_{i,j} f(X_{ij})(\theta_i^T e_j + b_i + b_j' - \log X_{ij})^2$. |
| **Final Embedding** | $e_w^{\text{final}} = (e_w + \theta_w) / 2$. | $e_w^{\text{final}} = (e_w + \theta_w) / 2$. |
| **Axes** | Not human-interpretable — arbitrary linear transform. Analogies still work. | غير قابلة للتفسير — تحويل خطي عشوائي. القياسات لا تزال تعمل. |

---

## Lecture 9: Sentiment Classification

### Detailed Lecture Summary
*   **Task:** Text → star rating (1–5). *(Slides 21–23)*
*   **Challenge:** Small labeled datasets (10K–100K words). Word embeddings enable generalization.
*   **Simple model:** *(Slide 22)*
    *   Look up embedding for each word → **average** (or sum) all embeddings → 300-D vector → softmax (5 classes).
    *   Works for variable-length reviews. **Problem:** Ignores word order.
    *   "Completely lacking **good** taste, **good** service, and **good** ambience" → averaging sees lots of "good" → misclassified as positive.
*   **RNN model:** *(Slide 23)*
    *   Feed embeddings sequentially into a many-to-one RNN → final hidden state → softmax.

$$\hat{y} = \text{softmax}(W\, a^{\langle T \rangle} + b)$$

    *   Captures word order: "not good" is negative, "lacking good taste" is negative.
    *   Generalizes to unseen words (e.g., "absent") if they're in the embedding training corpus.

### Key Takeaways
1.  Simple model (average embeddings → softmax): fast but ignores order.
2.  RNN model: captures word order, much better for nuanced sentiment.
3.  Pre-trained embeddings help generalize even with small labeled datasets.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Average Model** | Average embeddings → softmax. Ignores word order. | متوسط التضمينات → softmax. يتجاهل ترتيب الكلمات. |
| **RNN Model** | Embeddings → RNN → $\hat{y} = \text{softmax}(W a^{\langle T \rangle} + b)$. Captures order. | التضمينات → RNN → $\hat{y} = \text{softmax}(W a^{\langle T \rangle} + b)$. يلتقط الترتيب. |
| **Generalization** | Unseen words in labeled set but present in embedding corpus → still works. | كلمات غير موجودة في المجموعة المصنّفة لكن موجودة في مجموعة التضمين → تعمل. |

---

## Lecture 10: Debiasing Word Embeddings

### Detailed Lecture Summary
*   **Problem:** Embeddings trained on text can learn societal biases. *(Slides 24–25)*
    *   "Man : Computer Programmer :: Woman : Homemaker" — undesirable.
    *   "Father : Doctor :: Mother : Nurse" — reinforces stereotypes.
*   **Three-step debiasing algorithm [Bolukbasi et al., 2016]:**
    1.  **Identify bias direction:**
        *   Compute $e_{\text{he}} - e_{\text{she}}$, $e_{\text{male}} - e_{\text{female}}$, etc.
        *   Average these differences (or use SVD) → 1-D bias subspace. Remaining 299-D = non-bias subspace.
    2.  **Neutralize:**
        *   For every non-definitional word (doctor, babysitter, …) project onto the non-bias subspace (remove bias component).
        *   Definitional words (grandmother, grandfather, girl, boy) are left alone.
        *   A classifier identifies which words are definitional vs. non-definitional.
    3.  **Equalize:**
        *   For definitional pairs (grandmother/grandfather, girl/boy, she/he, …), adjust so they are equidistant from all neutralized words.
        *   Ensures babysitter is equally close to grandmother and grandfather.
*   **Importance:** ML algorithms influence college admissions, hiring, loan approval, criminal justice — bias has real-world impact.

### Key Takeaways
1.  Bias direction ≈ 1-D subspace found via difference vectors (he−she, male−female, …).
2.  Neutralize: project non-definitional words onto the 299-D non-bias subspace.
3.  Equalize: make definitional pairs equidistant from neutralized words.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Bias Direction** | Average of (he−she, male−female, …) or SVD → 1-D subspace. | متوسط (he−she, male−female, …) أو SVD → فضاء فرعي أحادي البعد. |
| **Neutralize** | Project non-definitional words onto 299-D non-bias subspace. | إسقاط الكلمات غير التعريفية على فضاء 299 بعد غير متحيز. |
| **Equalize** | Definitional pairs (grandmother/grandfather) made equidistant from neutral words. | أزواج تعريفية (جدة/جد) تصبح متساوية البعد عن الكلمات المحايدة. |

---

# Overall Summary

## Course 5, Week 2 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | Word Representation | One-hot: no similarity. Embeddings: dense ~300-D vectors capturing semantics. t-SNE for visualization. |
| 2 | Using Word Embeddings | Transfer learning: train on 1B+ words → use in small labeled tasks. Fine-tune optionally. |
| 3 | Properties of Word Embeddings | Analogy: $e_{\text{king}} - e_{\text{man}} + e_{\text{woman}} \approx e_{\text{queen}}$. Cosine similarity. |
| 4 | Embedding Matrix | $E$: $300 \times |V|$. $e_w = E \cdot o_w$ selects column $w$. |
| 5 | Learning Word Embeddings | Neural language model [Bengio et al.]: predict next word → good embeddings. Context choices vary. |
| 6 | Word2Vec (Skip-Gram) | Context $c$ → target $t$. Softmax $O(|V|)$ → hierarchical softmax $O(\log|V|)$. |
| 7 | Negative Sampling | 1 positive + $K$ negatives → binary classifiers. $P(y=1) = \sigma(\theta_t^T e_c)$. Sample $\propto f(w)^{3/4}$. |
| 8 | GloVe | Minimize $\sum f(X_{ij})(\theta_i^T e_j + b_i + b_j' - \log X_{ij})^2$. Average $\theta$ and $e$ for final embedding. |
| 9 | Sentiment Classification | Average embeddings → softmax (ignores order). RNN → softmax (captures order). Embeddings help small datasets. |
| 10 | Debiasing Word Embeddings | Identify bias direction → neutralize non-definitional words → equalize definitional pairs. |
