# Deep Learning Specialization — Course 4, Week 4: Special Applications — Face Recognition & Neural Style Transfer

## Key Terminology Glossary

> Quick-reference definitions for every specialized term introduced or assumed in this week. Terms are grouped by topic and ordered by first appearance.

### Face Recognition

| Term | Definition |
| :--- | :--- |
| **Face Verification** | Given an input image and a name/ID, output whether the input image is that of the claimed person. A **one-to-one** problem. |
| **Face Recognition** | Given a database of $K$ persons and an input image, output the ID if the image matches any of the $K$ persons, or "not recognized." A **one-to-many** problem — much harder than verification. |
| **Liveness Detection** | Checking whether the face presented to the system belongs to a **live human** (not a photo or video replay). Implemented via supervised learning (live vs. not live). |
| **One-Shot Learning** | Recognizing a person from **just one** example image. Standard softmax classifiers fail because the training set is too small and adding new people requires retraining. |
| **Similarity Function $d(\text{img}_1, \text{img}_2)$** | A function that outputs the **degree of difference** between two images. Small output → same person; large output → different persons. Compared against a threshold $\tau$. |
| **Siamese Network** | An architecture where **two identical ConvNets** (shared parameters) process two different input images and produce encodings $f(x^{(1)})$ and $f(x^{(2)})$. The distance between encodings measures similarity. [Taigman et al., 2014 — DeepFace] |
| **Encoding $f(x)$** | A vector (e.g., 128-dimensional) output by the ConvNet that **represents** the input image. The network is trained so that encodings of the same person are close and encodings of different persons are far apart. |
| **Triplet Loss** | A loss function that operates on **triplets** (Anchor, Positive, Negative). Pushes $\|f(A) - f(P)\|^2$ to be smaller than $\|f(A) - f(N)\|^2$ by at least a margin $\alpha$. [Schroff et al., 2015 — FaceNet] |
| **Margin $\alpha$** | A hyperparameter in the triplet loss that prevents the network from learning trivial solutions (e.g., all-zero encodings). Forces a minimum gap between positive and negative distances. Analogous to the margin in SVMs. |
| **Hard Triplets** | Triplets where $d(A, P) \approx d(A, N)$, making the constraint hard to satisfy. Training on hard triplets increases computational efficiency and learning signal. |
| **Binary Classification (Face Verification)** | An alternative to triplet loss: feed the two encodings into a logistic regression unit that outputs 1 (same person) or 0 (different persons). Uses element-wise differences $|f(x^{(i)})_k - f(x^{(j)})_k|$ as features. |
| **Chi-Squared Similarity** | An alternative feature formula: $\frac{(f(x^{(i)})_k - f(x^{(j)})_k)^2}{f(x^{(i)})_k + f(x^{(j)})_k}$. Explored in DeepFace. |

### Neural Style Transfer

| Term | Definition |
| :--- | :--- |
| **Neural Style Transfer** | Generating an image $G$ that combines the **content** of image $C$ with the **style** of image $S$. Optimizes pixel values of $G$ via gradient descent on a cost function. [Gatys et al., 2015] |
| **Content Image ($C$)** | The image whose structural content (objects, layout) should be preserved in the generated image. |
| **Style Image ($S$)** | The image whose artistic style (textures, colors, patterns) should be transferred to the generated image. |
| **Generated Image ($G$)** | The output image, initialized randomly and iteratively updated via gradient descent to minimize $J(G)$. |
| **Content Cost $J_{\text{content}}(C, G)$** | Measures how similar the **content** of $G$ is to $C$ by comparing hidden-layer activations: $J_{\text{content}}(C, G) = \frac{1}{2}\|a^{[l](C)} - a^{[l](G)}\|^2$. Layer $l$ is chosen neither too shallow nor too deep. |
| **Style Cost $J_{\text{style}}(S, G)$** | Measures how similar the **style** of $G$ is to $S$ using correlations between channel activations (Gram matrices). |
| **Gram Matrix (Style Matrix) $G^{[l]}$** | An $n_C^{[l]} \times n_C^{[l]}$ matrix where entry $G^{[l]}_{kk'}$ measures the **correlation** (unnormalized cross-covariance) between activations in channels $k$ and $k'$ at layer $l$. Captures which high-level features tend to co-occur. |
| **Frobenius Norm** | The element-wise sum of squares of a matrix, used to measure distance between two Gram matrices: $\|G^{[l](S)} - G^{[l](G)}\|_F^2$. |

### Visualizing ConvNets

| Term | Definition |
| :--- | :--- |
| **Activation Maximization** | A visualization technique: for a given hidden unit, find the input image patches that **maximize** that unit's activation. Reveals what feature the unit has learned to detect. [Zeiler & Fergus, 2013] |
| **Receptive Field** | The region of the input image that a particular hidden unit "sees" or can be influenced by. Grows larger in deeper layers. |

### 1D and 3D Generalizations

| Term | Definition |
| :--- | :--- |
| **1D Convolution** | Applying convolutional filters to 1D sequential data (e.g., EKG signals). A length-14 input convolved with a length-5 filter → length-10 output. Same parameter-sharing principle as 2D. |
| **3D Convolution** | Applying convolutional filters to 3D volumetric data (e.g., CT scans, video). A $14 \times 14 \times 14$ input convolved with a $5 \times 5 \times 5$ filter → $10 \times 10 \times 10$ output. |

---

## Lecture 1: What is Face Recognition?

### Detailed Lecture Summary
*   **Face recognition demo (Baidu):** *(Slides 1–2)*
    *   A face recognition system at Baidu's headquarters replaces RFID card swiping. Walking up to the turnstile with your face recognized → access granted.
    *   **Liveness detection** prevents using a printed photo. The system rejected Andrew's RFID card photo but recognized the live person. Liveness detection is a separate supervised learning problem (live vs. not live).
*   **Face verification vs. face recognition:** *(Slide 3)*
    *   **Verification (1:1):** Input = image + claimed ID → output = yes/no (is this person who they claim to be?).
    *   **Recognition (1:K):** Input = image → output = ID from database of $K$ persons, or "not recognized."
    *   Recognition is **much harder**: a verification system at 99% accuracy applied to $K = 100$ people has ~100× the chance of error. Need 99.9%+ verification accuracy for acceptable recognition performance.
*   **Strategy:** Build a **verification** system first (building block), then extend to recognition.

### Key Takeaways
1.  Face verification is 1:1; face recognition is 1:K — recognition requires much higher accuracy.
2.  Liveness detection is a separate supervised learning problem.
3.  A robust verification system is the foundation for recognition.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Face Verification** | Input image + ID → same person? (1:1 problem). | صورة + معرّف → هل هو نفس الشخص؟ (مشكلة 1:1). |
| **Face Recognition** | Input image → which of $K$ persons? (1:K problem). | صورة → أي من $K$ شخص؟ (مشكلة 1:K). |
| **Accuracy Requirement** | 99% verification → unacceptable for 100-person recognition. Need ≥ 99.9%. | 99% تحقق → غير مقبول لتعرّف 100 شخص. يحتاج ≥ 99.9%. |
| **Liveness Detection** | Supervised learning: live human vs. photo/video. | تعلم خاضع للإشراف: إنسان حي مقابل صورة/فيديو. |

---

## Lecture 2: One-Shot Learning

### Detailed Lecture Summary
*   **The problem:** *(Slides 4–5)*
    *   Face recognition requires recognizing a person from **just one** stored image per person.
    *   A standard softmax classifier with $K+1$ outputs (one per person + "none") doesn't work:
        *   Training set is too small for a robust ConvNet.
        *   Adding a new person requires **retraining** the entire network.
*   **Solution — learn a similarity function $d$:** *(Slide 6)*
    *   Instead of classifying directly, learn a function:

$$d(\text{img}_1, \text{img}_2) = \text{degree of difference between two images}$$

    *   Decision rule:
        *   If $d(\text{img}_1, \text{img}_2) \leq \tau$ → **same** person.
        *   If $d(\text{img}_1, \text{img}_2) > \tau$ → **different** persons.
    *   $\tau$ is a hyperparameter (threshold).
*   **Using $d$ for verification and recognition:**
    *   **Verification:** Compare the input image with the claimed person's stored image. If $d \leq \tau$, grant access.
    *   **Recognition:** Compare the input image with **every** stored image in the database. The person with the smallest $d$ (below $\tau$) is the match. If all $d > \tau$, output "not recognized."
*   **Key advantage:** Adding a new person simply means adding their image to the database — **no retraining** needed.

### Key Takeaways
1.  One-shot learning: recognize from a single stored example per person.
2.  Softmax classifiers fail for one-shot learning (too little data, rigid output size).
3.  Learn a similarity function $d$ instead — compare pairs of images, threshold on $\tau$.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **One-Shot Problem** | Recognize a person from just one stored image. | التعرّف على شخص من صورة واحدة مخزنة فقط. |
| **Why Softmax Fails** | Too few training examples; adding people requires retraining. | أمثلة تدريب قليلة جداً؛ إضافة أشخاص تتطلب إعادة التدريب. |
| **Similarity Function** | $d(\text{img}_1, \text{img}_2)$: small → same person, large → different. | $d(\text{img}_1, \text{img}_2)$: صغير → نفس الشخص، كبير → مختلف. |
| **Threshold $\tau$** | Hyperparameter: $d \leq \tau$ → same; $d > \tau$ → different. | معامل فائق: $d \leq \tau$ → نفسه؛ $d > \tau$ → مختلف. |
| **Scalability** | New person → just add image to database. No retraining. | شخص جديد → أضف صورة فقط. لا حاجة لإعادة التدريب. |

---

## Lecture 3: Siamese Network

### Detailed Lecture Summary
*   **Architecture:** *(Slides 7–8)*
    *   Feed image $x^{(1)}$ through a ConvNet → obtain a 128-dimensional encoding $f(x^{(1)})$.
    *   Feed image $x^{(2)}$ through the **same** ConvNet (shared parameters) → obtain $f(x^{(2)})$.
    *   The encoding comes from a fully connected layer deep in the network (not the final softmax).
*   **Distance function:** *(Slide 9)*

$$d(x^{(1)}, x^{(2)}) = \|f(x^{(1)}) - f(x^{(2)})\|^2$$

*   **Training objective:**
    *   If $x^{(i)}, x^{(j)}$ are the **same** person → want $\|f(x^{(i)}) - f(x^{(j)})\|^2$ to be **small**.
    *   If $x^{(i)}, x^{(j)}$ are **different** persons → want $\|f(x^{(i)}) - f(x^{(j)})\|^2$ to be **large**.
    *   Use backpropagation to vary all parameters to satisfy these conditions.
*   **Reference:** Taigman et al., 2014 — **DeepFace: Closing the Gap to Human-Level Performance.**

### Key Takeaways
1.  Siamese network = two identical ConvNets with shared parameters.
2.  Distance $d$ = squared L2 norm between the two 128D encodings.
3.  Training: push same-person encodings close, different-person encodings far apart.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Siamese Architecture** | Two identical ConvNets, shared parameters, produce encodings $f(x)$. | شبكتان متطابقتان، معلمات مشتركة، تنتجان ترميزات $f(x)$. |
| **Encoding** | 128D vector from a deep FC layer. Represents the face. | متجه 128 بُعد من طبقة متصلة بالكامل عميقة. يمثل الوجه. |
| **Distance** | $d(x^{(1)}, x^{(2)}) = \|f(x^{(1)}) - f(x^{(2)})\|^2$. | $d(x^{(1)}, x^{(2)}) = \|f(x^{(1)}) - f(x^{(2)})\|^2$. |
| **Learning Goal** | Same person → small distance. Different persons → large distance. | نفس الشخص → مسافة صغيرة. أشخاص مختلفون → مسافة كبيرة. |

---

## Lecture 4: Triplet Loss

### Detailed Lecture Summary
*   **Triplet formulation:** *(Slides 10–11)*
    *   Always look at **three** images simultaneously:
        *   **Anchor ($A$):** Reference image.
        *   **Positive ($P$):** Same person as the anchor.
        *   **Negative ($N$):** Different person from the anchor.
    *   **Learning objective:**

$$\|f(A) - f(P)\|^2 + \alpha \leq \|f(A) - f(N)\|^2$$

    *   Equivalently:

$$\|f(A) - f(P)\|^2 - \|f(A) - f(N)\|^2 + \alpha \leq 0$$

*   **Why the margin $\alpha$?**
    *   Without $\alpha$, the network can trivially satisfy the constraint by outputting $f(x) = \vec{0}$ for all $x$ (or identical encodings for all images).
    *   The margin forces $d(A, N)$ to be **at least $\alpha$ larger** than $d(A, P)$.
    *   Example: if $\alpha = 0.2$ and $d(A, P) = 0.5$, then $d(A, N)$ must be $\geq 0.7$.

*   **Triplet loss function:** *(Slide 12)*

$$\mathcal{L}(A, P, N) = \max\!\Big(\|f(A) - f(P)\|^2 - \|f(A) - f(N)\|^2 + \alpha,\; 0\Big)$$

    *   If the constraint is already satisfied ($\leq 0$), loss = 0 — no gradient, network stops caring.
    *   If violated ($> 0$), loss is positive — gradient descent pushes toward satisfaction.

*   **Overall cost function:**

$$J = \sum_{i=1}^{m} \mathcal{L}(A^{(i)}, P^{(i)}, N^{(i)})$$

    *   Sum over all triplets in the training set.

*   **Training data requirements:** *(Slide 14)*
    *   Need **multiple images per person** (e.g., 10,000 images of 1,000 persons → ~10 images per person on average).
    *   Cannot train with just one image per person — need anchor-positive pairs.
    *   After training, the system **can** do one-shot learning at inference time.

*   **Choosing hard triplets:** *(Slide 13)*
    *   Random triplets are too easy (random $A$ and $N$ are naturally very different) → gradient ≈ 0, no learning.
    *   Choose **hard** triplets where $d(A, P) \approx d(A, N)$ — forces the network to work harder.
    *   Increases computational efficiency of training.
    *   Details in [Schroff et al., 2015 — **FaceNet**].

*   **Practical note:** Large-scale commercial systems train on datasets of 1M–100M+ images. Pre-trained models are often available for download.

### Key Takeaways
1.  Triplet loss: $\mathcal{L} = \max(\|f(A)-f(P)\|^2 - \|f(A)-f(N)\|^2 + \alpha, 0)$.
2.  Margin $\alpha$ prevents trivial solutions (all-zero or constant encodings).
3.  Choose hard triplets (where $d(A,P) \approx d(A,N)$) for efficient training.
4.  Need multiple images per person for training, but only one for inference.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Triplet** | (Anchor, Positive, Negative): A & P = same person, A & N = different. | (مرساة، إيجابي، سلبي): A و P = نفس الشخص، A و N = مختلف. |
| **Loss Function** | $\max(\|f(A)-f(P)\|^2 - \|f(A)-f(N)\|^2 + \alpha, 0)$. | $\max(\|f(A)-f(P)\|^2 - \|f(A)-f(N)\|^2 + \alpha, 0)$. |
| **Margin $\alpha$** | Prevents trivial solutions. E.g., $\alpha=0.2$: $d(A,N)$ must exceed $d(A,P)$ by ≥ 0.2. | يمنع الحلول التافهة. مثلاً $\alpha=0.2$: $d(A,N)$ يجب أن يتجاوز $d(A,P)$ بـ ≥ 0.2. |
| **Hard Triplets** | Where $d(A,P) \approx d(A,N)$. Random triplets are too easy → no learning. | حيث $d(A,P) \approx d(A,N)$. الثلاثيات العشوائية سهلة جداً → لا تعلم. |
| **Training Data** | Need multiple images per person (e.g., 10K images, 1K persons). | أمثلة متعددة لكل شخص (مثلاً 10K صورة، 1K شخص). |
| **Inference** | One-shot: compare new image with single stored image per person. | لقطة واحدة: مقارنة الصورة الجديدة بصورة واحدة مخزنة لكل شخص. |

---

## Lecture 5: Face Verification and Binary Classification

### Detailed Lecture Summary
*   **Alternative to triplet loss — binary classification:** *(Slides 15–17)*
    *   Take two images → feed through the Siamese network → obtain encodings $f(x^{(1)})$ and $f(x^{(2)})$.
    *   Feed the element-wise differences into a **logistic regression** unit:

$$\hat{y} = \sigma\!\left(\sum_{k=1}^{128} w_k \,\big|f(x^{(i)})_k - f(x^{(j)})_k\big| + b\right)$$

    *   Target: $y = 1$ (same person) or $y = 0$ (different persons).
    *   The 128 absolute differences serve as **features** for the logistic regression unit, which has its own learnable weights $w_k$ and bias $b$.

*   **Alternative feature formula — chi-squared similarity:**

$$\frac{(f(x^{(i)})_k - f(x^{(j)})_k)^2}{f(x^{(i)})_k + f(x^{(j)})_k}$$

    *   Explored in DeepFace [Taigman et al., 2014].

*   **Training formulation:**
    *   Training input: pairs of images $(x^{(i)}, x^{(j)})$.
    *   Training label: $y \in \{0, 1\}$.
    *   Siamese network: same parameters (tied weights) for both branches.

*   **Deployment optimization — pre-computation:**
    *   Pre-compute and store $f(x)$ for every person in the database.
    *   At inference, only compute $f(x)$ for the **new** image and compare with stored encodings.
    *   Saves significant computation — no need to rerun the ConvNet for database images.
    *   Works for both triplet loss and binary classification approaches.

### Key Takeaways
1.  Face verification can be framed as binary classification: pair of images → same/different.
2.  Features: element-wise absolute differences $|f(x^{(i)})_k - f(x^{(j)})_k|$ fed to logistic regression.
3.  Pre-compute database encodings for fast deployment.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Binary Classification** | Pair of images → logistic regression → 0 (different) or 1 (same). | زوج صور → انحدار لوجستي → 0 (مختلف) أو 1 (نفسه). |
| **Feature Formula** | $\hat{y} = \sigma(\sum_k w_k|f(x^{(i)})_k - f(x^{(j)})_k| + b)$. | $\hat{y} = \sigma(\sum_k w_k|f(x^{(i)})_k - f(x^{(j)})_k| + b)$. |
| **Chi-Squared** | Alternative: $\frac{(f_k^{(i)} - f_k^{(j)})^2}{f_k^{(i)} + f_k^{(j)}}$. | بديل: $\frac{(f_k^{(i)} - f_k^{(j)})^2}{f_k^{(i)} + f_k^{(j)}}$. |
| **Pre-Computation** | Store $f(x)$ for all database images. Only compute for new image at inference. | تخزين $f(x)$ لجميع صور قاعدة البيانات. حساب فقط للصورة الجديدة عند الاستدلال. |
| **Training Data** | Pairs $(x^{(i)}, x^{(j)})$ with label $y \in \{0,1\}$. | أزواج $(x^{(i)}, x^{(j)})$ مع تسمية $y \in \{0,1\}$. |

---

## Lecture 6: What is Neural Style Transfer?

### Detailed Lecture Summary
*   **Concept:** *(Slides 18–19)*
    *   Combine the **content** of one image ($C$) with the **style** of another image ($S$) to produce a new **generated** image ($G$).
    *   Example 1: Stanford University campus (content) + Van Gogh's Starry Night (style) → Stanford campus painted in Starry Night style.
    *   Example 2: Golden Gate Bridge (content) + Picasso painting (style) → Golden Gate in Picasso style.
    *   Examples generated by Justin Johnson.
*   **Notation:**
    *   $C$ = content image, $S$ = style image, $G$ = generated image.
*   **Prerequisite:** Understanding what ConvNet layers compute → next lecture visualizes layer activations.

### Key Takeaways
1.  Neural style transfer: content of $C$ + style of $S$ → generated image $G$.
2.  Implementation requires understanding features at various ConvNet layers.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Neural Style Transfer** | Merge content of $C$ with style of $S$ → generate $G$. | دمج محتوى $C$ مع أسلوب $S$ → توليد $G$. |
| **Examples** | Stanford + Starry Night; Golden Gate + Picasso. | ستانفورد + ليلة مرصعة؛ البوابة الذهبية + بيكاسو. |
| **Notation** | $C$ = content, $S$ = style, $G$ = generated. | $C$ = محتوى، $S$ = أسلوب، $G$ = مُولَّد. |

---

## Lecture 7: What Are Deep ConvNets Learning?

### Detailed Lecture Summary
*   **Visualization method — activation maximization:** *(Slides 20–28)*
    *   For a given hidden unit: scan the training set and find the **9 image patches** that **maximize** that unit's activation.
    *   In layer 1, each unit sees a small receptive field → plot small patches.
    *   [Zeiler & Fergus, 2013 — *Visualizing and Understanding Convolutional Networks*].

*   **Layer-by-layer progression:**
    *   **Layer 1:** Detects simple features — edges at various orientations, specific color shades (green edges, orange patches).
    *   **Layer 2:** More complex patterns — vertical textures, rounded shapes, thin vertical lines.
    *   **Layer 3:** Even more complex — parts of objects (car shapes, people, honeycomb/square textures).
    *   **Layer 4:** Object parts — dog faces (specific breed), water, bird legs.
    *   **Layer 5:** Full objects and high-level concepts — dogs (varied breeds), keyboards/dotted textures, text, flowers.

*   **Key insight:** Shallow layers detect **simple, local features** (edges, colors). Deeper layers detect **complex, global features** (objects, textures). The receptive field grows with depth.

### Key Takeaways
1.  Activation maximization: find image patches that most activate a given neuron.
2.  Layer 1 → edges/colors. Layer 2 → textures. Layer 3 → object parts. Layers 4–5 → full objects.
3.  Deeper layers have larger receptive fields and detect increasingly abstract features.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Activation Maximization** | Find 9 image patches that maximize each unit's activation. | إيجاد 9 رقع صور تعظّم تنشيط كل وحدة. |
| **Layer 1** | Simple: edges, color shades. Small receptive field. | بسيط: حواف، ظلال ألوان. حقل استقبال صغير. |
| **Layer 2** | Textures, rounded shapes, lines. | أنسجة، أشكال مستديرة، خطوط. |
| **Layer 3** | Object parts: cars, people, regular textures. | أجزاء كائنات: سيارات، أشخاص، أنسجة منتظمة. |
| **Layers 4–5** | Full objects: dogs, water, keyboards, flowers. Large receptive field. | كائنات كاملة: كلاب، ماء، لوحات مفاتيح، أزهار. حقل استقبال كبير. |

---

## Lecture 8: Cost Function

### Detailed Lecture Summary
*   **Overall cost function:** *(Slides 29–31)*

$$J(G) = \alpha \, J_{\text{content}}(C, G) + \beta \, J_{\text{style}}(S, G)$$

    *   $\alpha$ and $\beta$ are hyperparameters controlling the relative weight of content vs. style.
    *   Two hyperparameters may seem redundant (one ratio suffices), but the original paper [Gatys et al., 2015] used two, and the convention is followed here.

*   **Algorithm:**
    1.  **Initialize** $G$ randomly (e.g., $100 \times 100 \times 3$ white noise image).
    2.  **Use gradient descent** to minimize $J(G)$:

$$G := G - \frac{\partial J(G)}{\partial G}$$

    *   You are updating the **pixel values** of $G$ (not the neural network weights — the ConvNet is pre-trained and fixed).
    3.  Over iterations, $G$ evolves from random noise → an image that looks like the content rendered in the target style.

*   **Reference:** Gatys et al., 2015 — *A Neural Algorithm of Artistic Style.*

### Key Takeaways
1.  $J(G) = \alpha J_{\text{content}} + \beta J_{\text{style}}$ — weighted sum of content and style costs.
2.  Gradient descent updates the **pixels** of $G$ (not the ConvNet parameters).
3.  $G$ is initialized as random noise and iteratively refined.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Cost Function** | $J(G) = \alpha J_{\text{content}}(C, G) + \beta J_{\text{style}}(S, G)$. | $J(G) = \alpha J_{\text{content}}(C, G) + \beta J_{\text{style}}(S, G)$. |
| **Hyperparameters** | $\alpha$ (content weight), $\beta$ (style weight). | $\alpha$ (وزن المحتوى)، $\beta$ (وزن الأسلوب). |
| **Optimization** | Gradient descent on pixel values of $G$. ConvNet is frozen (pre-trained). | نزول التدرج على قيم بكسلات $G$. الشبكة مجمّدة (مدربة مسبقاً). |
| **Initialization** | $G$ starts as random noise; evolves into styled content image. | $G$ يبدأ كضوضاء عشوائية؛ يتطور لصورة محتوى بأسلوب. |

---

## Lecture 9: Content Cost Function

### Detailed Lecture Summary
*   **Choosing layer $l$:** *(Slides 32–33)*
    *   If $l$ is **too shallow** (e.g., layer 1) → forces $G$ to have nearly identical pixel values as $C$.
    *   If $l$ is **too deep** → only requires high-level similarity (e.g., "there's a dog somewhere").
    *   In practice: choose a **middle** layer.
*   **Using a pre-trained ConvNet** (e.g., VGG):
    *   Let $a^{[l](C)}$ = activations at layer $l$ when $C$ is passed through.
    *   Let $a^{[l](G)}$ = activations at layer $l$ when $G$ is passed through.
*   **Content cost formula:**

$$J_{\text{content}}(C, G) = \frac{1}{2}\|a^{[l](C)} - a^{[l](G)}\|^2$$

    *   Element-wise squared L2 norm between the two activation volumes (unrolled into vectors).
    *   The $\frac{1}{2}$ normalization constant doesn't matter much — absorbed by $\alpha$.

*   **Effect:** Gradient descent on $J(G)$ incentivizes $G$ to have similar layer-$l$ activations as $C$, preserving the **content structure** of the original image.

### Key Takeaways
1.  Content cost = squared difference between layer-$l$ activations of $C$ and $G$.
2.  Layer choice: middle layers balance pixel-level fidelity vs. semantic similarity.
3.  Uses a frozen pre-trained ConvNet (e.g., VGG).

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Content Cost** | $J_{\text{content}}(C,G) = \frac{1}{2}\|a^{[l](C)} - a^{[l](G)}\|^2$. | $J_{\text{content}}(C,G) = \frac{1}{2}\|a^{[l](C)} - a^{[l](G)}\|^2$. |
| **Layer Choice** | Too shallow → pixel matching. Too deep → only semantic. Middle layer is best. | ضحلة جداً → مطابقة بكسل. عميقة جداً → دلالية فقط. الطبقة الوسطى هي الأفضل. |
| **Pre-Trained ConvNet** | VGG or similar. Frozen — not trained during style transfer. | VGG أو مشابه. مجمّدة — لا تُدرَّب أثناء نقل الأسلوب. |

---

## Lecture 10: Style Cost Function

### Detailed Lecture Summary
*   **Defining "style" — correlation between channels:** *(Slides 34–36)*
    *   At layer $l$, the activation volume has shape $n_H^{[l]} \times n_W^{[l]} \times n_C^{[l]}$.
    *   **Style** = how correlated the activations are **across different channels**.
    *   Example: if channel $k$ detects vertical textures and channel $k'$ detects orange tint, high correlation means vertical textures tend to co-occur with orange tint in the image.
    *   Uncorrelated → vertical texture appears without orange tint.
    *   The pattern of correlations across all channel pairs captures the image's style.

*   **Gram matrix (style matrix) $G^{[l]}$:** *(Slide 37)*
    *   Size: $n_C^{[l]} \times n_C^{[l]}$ (square, indexed by channel pairs).
    *   Let $a^{[l]}_{i,j,k}$ = activation at position $(i, j)$ in channel $k$ of layer $l$.

$$G^{[l]}_{kk'} = \sum_{i=1}^{n_H^{[l]}} \sum_{j=1}^{n_W^{[l]}} a^{[l]}_{ijk} \cdot a^{[l]}_{ijk'}$$

    *   This is the **unnormalized cross-covariance** (not subtracting the mean — technically not "correlation" in the strict statistical sense).
    *   If channels $k$ and $k'$ tend to activate together → $G^{[l]}_{kk'}$ is large.
    *   If uncorrelated → $G^{[l]}_{kk'}$ is small.

*   **Compute for both images:**
    *   $G^{[l](S)}$ — Gram matrix from the **style** image.
    *   $G^{[l](G)}$ — Gram matrix from the **generated** image.

*   **Style cost for one layer:** *(Slide 38)*

$$J_{\text{style}}^{[l]}(S, G) = \frac{1}{(2 n_H^{[l]} n_W^{[l]} n_C^{[l]})^2} \sum_{k}\sum_{k'}\left(G^{[l](S)}_{kk'} - G^{[l](G)}_{kk'}\right)^2$$

    *   This is the **Frobenius norm squared** of the difference between the two Gram matrices, with a normalization constant.
    *   The normalization constant doesn't matter much — absorbed by $\beta$.

*   **Multi-layer style cost:**

$$J_{\text{style}}(S, G) = \sum_{l} \lambda^{[l]} \, J_{\text{style}}^{[l]}(S, G)$$

    *   Sum style costs from **multiple layers**, weighted by hyperparameters $\lambda^{[l]}$.
    *   Using multiple layers captures both low-level style (edges, small textures from early layers) and high-level style (larger patterns from deeper layers).
    *   Produces more visually pleasing results.

*   **Final overall cost:**

$$J(G) = \alpha \, J_{\text{content}}(C, G) + \beta \, J_{\text{style}}(S, G)$$

    *   Minimize with gradient descent (or a more sophisticated optimizer) → neural artwork.

### Key Takeaways
1.  Style = correlations between channel activations → captured by the Gram matrix.
2.  $G^{[l]}_{kk'} = \sum_{i,j} a^{[l]}_{ijk} \cdot a^{[l]}_{ijk'}$ — unnormalized cross-covariance.
3.  Style cost = Frobenius norm squared between Gram matrices of $S$ and $G$.
4.  Use multiple layers for richer style capture: $J_{\text{style}} = \sum_l \lambda^{[l]} J_{\text{style}}^{[l]}$.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Style Definition** | Correlation between channel activations at layer $l$. | الارتباط بين تنشيطات القنوات في الطبقة $l$. |
| **Gram Matrix** | $G^{[l]}_{kk'} = \sum_{i,j} a^{[l]}_{ijk} \cdot a^{[l]}_{ijk'}$. Size: $n_C \times n_C$. | $G^{[l]}_{kk'} = \sum_{i,j} a^{[l]}_{ijk} \cdot a^{[l]}_{ijk'}$. الحجم: $n_C \times n_C$. |
| **Style Cost (1 layer)** | $\frac{1}{(2n_H n_W n_C)^2}\|G^{[l](S)} - G^{[l](G)}\|_F^2$. | $\frac{1}{(2n_H n_W n_C)^2}\|G^{[l](S)} - G^{[l](G)}\|_F^2$. |
| **Multi-Layer** | $J_{\text{style}} = \sum_l \lambda^{[l]} J_{\text{style}}^{[l]}$ — combines early + deep layers. | $J_{\text{style}} = \sum_l \lambda^{[l]} J_{\text{style}}^{[l]}$ — يجمع الطبقات المبكرة + العميقة. |
| **Overall Cost** | $J(G) = \alpha J_{\text{content}} + \beta J_{\text{style}}$. | $J(G) = \alpha J_{\text{content}} + \beta J_{\text{style}}$. |

---

## Lecture 11: 1D and 3D Generalizations

### Detailed Lecture Summary
*   **From 2D to 1D convolution:** *(Slides 39–40)*
    *   2D: $14 \times 14$ input, $5 \times 5$ filter → $10 \times 10$ output. With channels: $14 \times 14 \times 3$ input, $5 \times 5 \times 3$ filter, 16 filters → $10 \times 10 \times 16$.
    *   1D: $14$-length input, $5$-length filter → $10$-length output. With channels: $14 \times 1$ input, $5 \times 1$ filter, 16 filters → $10 \times 16$.
    *   Next layer: $10 \times 16$ input, $5 \times 16$ filter, 32 filters → $6 \times 32$.
    *   **Application:** EKG (electrocardiogram) — 1D time series of voltages as the heart beats. Same filter applied at every position detects features (heartbeats) regardless of timing.
    *   Note: For many 1D/sequence problems, **recurrent neural networks** (RNNs, LSTMs) are also commonly used — covered in Course 5.

*   **3D convolution:** *(Slides 41–54)*
    *   3D volumes: height × width × depth (e.g., CT scans — slices through the body).
    *   $14 \times 14 \times 14$ input, $5 \times 5 \times 5$ filter → $10 \times 10 \times 10$ output.
    *   With channels: $14 \times 14 \times 14 \times 1$ input, $5 \times 5 \times 5 \times 1$ filter, 16 filters → $10 \times 10 \times 10 \times 16$.
    *   Next layer: $10 \times 10 \times 10 \times 16$ input, $5 \times 5 \times 5 \times 16$ filter, 32 filters → $6 \times 6 \times 6 \times 32$.
    *   **Applications:** CT/CAT scans (medical), movie/video data (time as the third spatial dimension — detect motion, actions).

*   **Key principle:** The same parameter-sharing and local-connectivity ideas from 2D ConvNets generalize directly to 1D and 3D.

### Key Takeaways
1.  1D conv: for time series (EKG, etc.). Same filter at every position → detect temporal features.
2.  3D conv: for volumetric data (CT scans, video). $f \times f \times f$ filters over 3D volumes.
3.  All the same ConvNet principles (parameter sharing, local connectivity) apply.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **1D Convolution** | Input length-14, filter length-5 → output length-10. Application: EKG. | مدخل بطول 14، مرشح بطول 5 → ناتج بطول 10. التطبيق: تخطيط القلب. |
| **3D Convolution** | Input $14^3$, filter $5^3$ → output $10^3$. Application: CT scans, video. | مدخل $14^3$، مرشح $5^3$ → ناتج $10^3$. التطبيق: أشعة مقطعية، فيديو. |
| **Parameter Sharing** | Same principle as 2D: same filter applied at all positions. | نفس المبدأ كـ 2D: نفس المرشح مطبق في جميع المواقع. |
| **Alternatives for 1D** | RNNs and LSTMs also used for sequence data (Course 5). | RNNs و LSTMs تُستخدم أيضاً لبيانات التسلسل (الدورة 5). |

---

# Overall Summary

## Course 4, Week 4 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | What is Face Recognition? | Verification (1:1) vs. recognition (1:K). Recognition needs much higher accuracy. Build verification first. |
| 2 | One-Shot Learning | Recognize from one example. Learn similarity $d(\text{img}_1, \text{img}_2)$ instead of softmax. Threshold $\tau$. |
| 3 | Siamese Network | Two identical ConvNets, shared params → 128D encodings. $d = \|f(x^{(1)}) - f(x^{(2)})\|^2$. [Taigman et al., 2014] |
| 4 | Triplet Loss | $\mathcal{L} = \max(\|f(A)-f(P)\|^2 - \|f(A)-f(N)\|^2 + \alpha, 0)$. Margin $\alpha$ prevents trivial solutions. Hard triplets for efficiency. [Schroff et al., 2015] |
| 5 | Face Verification as Binary Classification | Logistic regression on $|f(x^{(i)})_k - f(x^{(j)})_k|$ → 0/1. Pre-compute database encodings for fast deployment. |
| 6 | What is Neural Style Transfer? | Content of $C$ + style of $S$ → generated image $G$. [Gatys et al., 2015] |
| 7 | What Are Deep ConvNets Learning? | Layer 1: edges. Layer 2: textures. Layers 3–5: object parts → full objects. Activation maximization. [Zeiler & Fergus, 2013] |
| 8 | Cost Function | $J(G) = \alpha J_{\text{content}}(C,G) + \beta J_{\text{style}}(S,G)$. Gradient descent on pixel values of $G$. |
| 9 | Content Cost Function | $J_{\text{content}} = \frac{1}{2}\|a^{[l](C)} - a^{[l](G)}\|^2$. Middle layer $l$. Frozen pre-trained ConvNet. |
| 10 | Style Cost Function | Gram matrix $G^{[l]}_{kk'}=\sum_{i,j}a_{ijk}a_{ijk'}$. Style cost = Frobenius norm of Gram matrix differences. Multi-layer: $\sum_l \lambda^{[l]} J_{\text{style}}^{[l]}$. |
| 11 | 1D and 3D Generalizations | 1D conv for EKG/time series. 3D conv for CT scans/video. Same ConvNet principles apply. |