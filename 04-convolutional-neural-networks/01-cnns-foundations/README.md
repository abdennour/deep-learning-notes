 # Deep Learning Specialization — Course 4, Week 1: Foundations of Convolutional Neural Networks

## Lecture 1: Computer Vision

### Detailed Lecture Summary
*   **Computer Vision Applications:**
    *   **Image Classification (Image Recognition):** Given an image (e.g., 64×64), determine what it is (e.g., cat or not).
    *   **Object Detection:** Detect *and localize* objects in an image (e.g., draw bounding boxes around cars for self-driving).
    *   **Neural Style Transfer:** Combine a content image with a style image (e.g., Picasso painting) to repaint the content in that style.
*   **The Problem with Large Images:**
    *   A 64×64×3 image → 12,288 input features. Manageable.
    *   A 1000×1000×3 image → **3 million** input features.
    *   With just 1,000 hidden units in the first layer, $W^{[1]}$ would be $1000 \times 3{,}000{,}000 = $ **3 billion parameters**. This is infeasible — overfitting risk + massive computational/memory cost.
*   **Solution:** The **convolution operation** — the fundamental building block of CNNs — allows processing large images with far fewer parameters.
*   **Cross-fertilization:** CV research has inspired innovations in speech recognition and other fields.

### Key Takeaways
1.  CNNs enable image classification, object detection, and neural style transfer.
2.  Fully connected networks are infeasible for large images due to billions of parameters.
3.  Convolution is the core operation that makes working with large images practical.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Image Classification** | Classify an image (e.g., cat or not). Input: 64×64×3 = 12,288. | تصنيف الصورة (مثلاً: قطة أم لا). المدخلات: 64×64×3 = 12,288. |
| **Object Detection** | Detect + localize objects with bounding boxes. | كشف + تحديد مواقع الكائنات بمربعات إحاطة. |
| **Neural Style Transfer** | Repaint content image in the style of another image. | إعادة رسم صورة المحتوى بأسلوب صورة أخرى. |
| **Large Image Problem** | 1000×1000×3 → 3M features → 3B parameters with FC layer. | 1000×1000×3 → 3 مليون ميزة → 3 مليار معامل مع طبقة متصلة بالكامل. |
| **Convolution** | Fundamental operation that enables processing large images efficiently. | العملية الأساسية التي تمكّن من معالجة الصور الكبيرة بكفاءة. |

---

## Lecture 2: Edge Detection Example

### Detailed Lecture Summary
*   **Hierarchical Feature Detection:** Early CNN layers detect edges → middle layers detect parts of objects → later layers detect complete objects (e.g., faces).
*   **The Convolution Operation:**
    *   Take a 6×6 grayscale image and convolve it with a 3×3 **filter** (also called **kernel**).
    *   Notation: Image $*$ Filter = Output. (The $*$ denotes convolution, not element-wise multiplication.)
    *   Output size: $6 \times 6 * 3 \times 3 \rightarrow 4 \times 4$.
*   **How It Works:**
    1.  Place the 3×3 filter on the upper-left 3×3 region of the image.
    2.  Compute the **element-wise product** of 9 pairs and **sum** them → one output value.
    3.  **Slide** the filter one step right, repeat. Continue row by row.
    4.  Result: a 4×4 output matrix.
*   **Vertical Edge Detection Intuition:**
    *   Filter: $\begin{bmatrix} 1 & 0 & -1 \\ 1 & 0 & -1 \\ 1 & 0 & -1 \end{bmatrix}$ — bright pixels on the left, dark on the right.
    *   Example: Image with 10s on the left half, 0s on the right half → convolution produces 30s in the middle columns → detects the **vertical edge** transition.
*   **Programming Implementations:** `conv_forward`, `tf.nn.conv2d`, Keras `Conv2D`.

### Key Takeaways
1.  Convolution = slide a filter over an image, compute element-wise product + sum at each position.
2.  A 6×6 image convolved with a 3×3 filter → 4×4 output.
3.  The vertical edge filter detects regions where pixel intensity transitions from bright (left) to dark (right).

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Convolution Operation** | Slide filter over image, element-wise product + sum at each position. | تمرير المرشح فوق الصورة، ضرب عنصري + جمع في كل موضع. |
| **Filter / Kernel** | A small matrix (e.g., 3×3) used to detect features. | مصفوفة صغيرة (مثلاً 3×3) تُستخدم لاكتشاف الميزات. |
| **Output Dimension** | $n \times n * f \times f \rightarrow (n - f + 1) \times (n - f + 1)$. | $n \times n * f \times f \rightarrow (n - f + 1) \times (n - f + 1)$. |
| **Vertical Edge Filter** | $[1, 0, -1]$ columns — bright left, dark right. | أعمدة $[1, 0, -1]$ — ساطع يساراً، داكن يميناً. |

---

## Lecture 3: More Edge Detection

### Detailed Lecture Summary
*   **Positive vs. Negative Edges:**
    *   Light-to-dark transition → positive values (e.g., 30).
    *   Dark-to-light transition → negative values (e.g., −30).
    *   Take absolute values if you don't care about the direction.
*   **Horizontal Edge Detection:** Rotate the vertical filter 90°:
    *   Vertical: $\begin{bmatrix} 1 & 0 & -1 \\ 1 & 0 & -1 \\ 1 & 0 & -1 \end{bmatrix}$ → Horizontal: $\begin{bmatrix} 1 & 1 & 1 \\ 0 & 0 & 0 \\ -1 & -1 & -1 \end{bmatrix}$
*   **Named Filters:**
    *   **Sobel filter:** $\begin{bmatrix} 1 & 0 & -1 \\ 2 & 0 & -2 \\ 1 & 0 & -1 \end{bmatrix}$ — gives more weight to the central pixel, slightly more robust.
    *   **Scharr filter:** $\begin{bmatrix} 3 & 0 & -3 \\ 10 & 0 & -10 \\ 3 & 0 & -3 \end{bmatrix}$ — different properties.
*   **Key Deep Learning Insight:** Instead of hand-coding filter values, **learn the 9 parameters via backpropagation**. The network can learn to detect:
    *   Vertical edges, horizontal edges.
    *   Edges at 45°, 70°, 73°, or any arbitrary angle.
    *   Features that "we might not even have a name for."
*   This idea — treating filter values as learnable parameters — is **one of the most powerful ideas in computer vision**.

### Key Takeaways
1.  Positive output = light-to-dark edge; negative = dark-to-light.
2.  Sobel and Scharr are classic hand-coded filters, but deep learning **learns** better filters automatically.
3.  Learned filters can detect edges at any angle or even unnamed features.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Edge Direction** | Positive = light→dark, Negative = dark→light. | موجب = فاتح→غامق، سالب = غامق→فاتح. |
| **Sobel Filter** | $[1,2,1; 0,0,0; -1,-2,-1]$ — more weight on center pixel. | $[1,2,1; 0,0,0; -1,-2,-1]$ — وزن أكبر للبكسل المركزي. |
| **Scharr Filter** | $[3,10,3; 0,0,0; -3,-10,-3]$ — different properties. | $[3,10,3; 0,0,0; -3,-10,-3]$ — خصائص مختلفة. |
| **Learnable Filters** | Treat 9 filter values as parameters, learn via backprop. | اعتبار قيم المرشح التسعة معاملات، وتعلّمها بالانتشار العكسي. |

---

## Lecture 4: Padding

### Detailed Lecture Summary
*   **Two Problems with Basic Convolution:**
    1.  **Shrinking output:** Every convolution reduces spatial dimensions. An $n \times n$ image convolved with $f \times f$ gives $(n - f + 1) \times (n - f + 1)$. After many layers, the image shrinks to 1×1.
    2.  **Edge/corner pixels are underrepresented:** Corner pixels are touched by only one filter position; center pixels are touched by many. Information at the borders is "thrown away."
*   **Solution — Padding:** Before convolving, add a border of $p$ pixels (filled with **zeros**) around the image.
    *   A 6×6 image padded with $p = 1$ → 8×8 → convolved with 3×3 → back to **6×6** output.
    *   General formula: Output = $(n + 2p - f + 1) \times (n + 2p - f + 1)$.
*   **Two Padding Conventions:**
    *   **"Valid" convolution:** $p = 0$ (no padding). Output shrinks.
    *   **"Same" convolution:** Pad so output size = input size. Requires $p = \frac{f - 1}{2}$.
*   **Why $f$ Is Usually Odd:**
    1.  Odd $f$ gives symmetric padding ($p$ is a whole number).
    2.  Odd filters have a **central pixel** — useful for referencing the filter's position.
    *   Common filter sizes: 1×1, 3×3, 5×5, 7×7.

### Key Takeaways
1.  Padding prevents images from shrinking with every convolution.
2.  "Valid" = no padding; "Same" = pad so output matches input ($p = \frac{f-1}{2}$).
3.  Filters are almost always odd-sized (3×3, 5×5, 7×7).

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Shrinking Problem** | Each convolution reduces dimensions by $(f-1)$ per axis. | كل عملية طي تقلّص الأبعاد بمقدار $(f-1)$ لكل محور. |
| **Padding** | Add $p$ rows/cols of zeros around the image. | إضافة $p$ صفوف/أعمدة من الأصفار حول الصورة. |
| **Valid Convolution** | $p = 0$. Output: $(n - f + 1) \times (n - f + 1)$. | $p = 0$. الناتج: $(n - f + 1) \times (n - f + 1)$. |
| **Same Convolution** | $p = \frac{f-1}{2}$. Output = input size. | $p = \frac{f-1}{2}$. حجم الناتج = حجم المدخل. |
| **Odd Filter Sizes** | Convention: $f$ is always odd (3, 5, 7). Symmetric padding + central pixel. | الأعراف: $f$ دائماً فردي (3, 5, 7). حشو متماثل + بكسل مركزي. |

---

## Lecture 5: Strided Convolutions

### Detailed Lecture Summary
*   **Stride ($s$):** Instead of shifting the filter by 1 pixel at a time, shift by $s$ pixels.
    *   Example: 7×7 image, 3×3 filter, stride $s = 2$ → output is **3×3**.
*   **General Output Size Formula:**

$$n_{\text{out}} = \left\lfloor \frac{n + 2p - f}{s} + 1 \right\rfloor$$

*   The $\lfloor \cdot \rfloor$ (floor) handles cases where the fraction isn't an integer — the filter must fit entirely within the (possibly padded) image.
*   **Cross-Correlation vs. Convolution:**
    *   Mathematically, true convolution requires **flipping** the filter horizontally and vertically before sliding.
    *   In deep learning, we **skip the flip** — this is technically **cross-correlation**.
    *   By convention, deep learning calls it "convolution" anyway, because the flip doesn't matter (the network learns whatever filter values it needs). The flip only matters for the **associativity** property $(A * B) * C = A * (B * C)$, which isn't needed for neural networks.

### Key Takeaways
1.  Stride $s$ controls how far the filter jumps — larger stride = smaller output.
2.  Output size: $\lfloor \frac{n + 2p - f}{s} + 1 \rfloor$.
3.  DL "convolution" is technically cross-correlation (no flip), but the distinction doesn't matter in practice.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Stride** | Filter shifts by $s$ pixels instead of 1. Larger $s$ → smaller output. | يتحرك المرشح بمقدار $s$ بكسلات بدلاً من 1. $s$ أكبر → ناتج أصغر. |
| **Output Formula** | $\lfloor \frac{n + 2p - f}{s} + 1 \rfloor$. | $\lfloor \frac{n + 2p - f}{s} + 1 \rfloor$. |
| **Cross-Correlation vs. Convolution** | DL skips filter flip. Technically cross-correlation, but called "convolution" by convention. | التعلم العميق يتخطى قلب المرشح. تقنياً ارتباط متبادل، لكن يُسمى "طي" بالاصطلاح. |

---

## Lecture 6: Convolutions Over Volume

### Detailed Lecture Summary
*   **3D Convolution (RGB Images):**
    *   Input: $n_H \times n_W \times n_C$ (e.g., 6×6×3 for RGB).
    *   Filter: $f \times f \times n_C$ (e.g., 3×3×3). **The filter's channel count must match the input's channel count.**
    *   Output: $(n_H - f + 1) \times (n_W - f + 1) \times 1$ — a **2D** activation map (4×4 in the example).
*   **How It Works:** The 3×3×3 filter has 27 values. At each position, compute element-wise product across all 27 values (all 3 channels), sum them → one scalar output.
*   **Selective Channel Detection:**
    *   To detect vertical edges **only** in the red channel: set red channel of filter to $[1,0,-1]$ pattern, set green and blue channels to all zeros.
    *   To detect vertical edges in **any** channel: use $[1,0,-1]$ pattern in all three channels.
*   **Multiple Filters:**
    *   Apply $n_C'$ different filters → get $n_C'$ different 2D outputs → **stack** them to form a 3D output volume.
    *   Example: 6×6×3 input, two 3×3×3 filters → two 4×4 outputs → stack → **4×4×2** output.
*   **General Formula:** Input $n \times n \times n_C$ convolved with $n_C'$ filters of size $f \times f \times n_C$ → output $(n - f + 1) \times (n - f + 1) \times n_C'$.
*   **Terminology:** The third dimension is called **channels** (preferred) or **depth** (less preferred, ambiguous with network depth).

### Key Takeaways
1.  Filter channels must match input channels. Output depth = number of filters.
2.  Multiple filters detect multiple features simultaneously.
3.  Stacking outputs from multiple filters creates a 3D volume for the next layer.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **3D Convolution** | Filter: $f \times f \times n_C$. Must match input channels. | المرشح: $f \times f \times n_C$. يجب أن يطابق قنوات المدخل. |
| **27 Multiplications** | 3×3×3 filter = 27 element-wise products summed per position. | مرشح 3×3×3 = 27 عملية ضرب عنصري مجموعة لكل موضع. |
| **Multiple Filters** | Use $n_C'$ filters → output volume has depth $n_C'$. | استخدام $n_C'$ مرشحات → عمق حجم الناتج $n_C'$. |
| **Output Volume** | $(n-f+1) \times (n-f+1) \times n_C'$ (with $s=1, p=0$). | $(n-f+1) \times (n-f+1) \times n_C'$ (عند $s=1, p=0$). |

---

## Lecture 7: One Layer of a Convolutional Network

### Detailed Lecture Summary
*   **Building a Conv Layer:** A single convolutional layer consists of:
    1.  **Convolution:** Input × Filters → feature maps.
    2.  **Add bias:** One scalar bias $b$ per filter, added to all elements of that filter's output (via broadcasting).
    3.  **Non-linearity:** Apply activation (typically ReLU).
    *   Result: activation $a^{[l]}$ — a 3D volume.
*   **Mapping to Standard NN Notation:**
    *   Input = $a^{[0]}$ (same as $x$).
    *   Filters play the role of $W^{[1]}$.
    *   Convolution output (before activation) = $z^{[1]} = W^{[1]} \cdot a^{[0]} + b^{[1]}$.
    *   After ReLU: $a^{[1]} = g(z^{[1]})$.
*   **Parameter Count Example:**
    *   10 filters of size 3×3×3: each has $3 \times 3 \times 3 = 27$ weights + 1 bias = **28** parameters.
    *   Total: $28 \times 10 = $ **280 parameters**.
    *   **Key insight:** This count is **independent of input image size** — whether the image is 1000×1000 or 5000×5000, this layer still has only 280 parameters. This makes CNNs **resistant to overfitting**.
*   **Notation for Layer $l$:**

    | Symbol | Meaning |
    | :--- | :--- |
    | $f^{[l]}$ | Filter size |
    | $p^{[l]}$ | Padding |
    | $s^{[l]}$ | Stride |
    | $n_C^{[l]}$ | Number of filters (= output channels) |
    | Input | $n_H^{[l-1]} \times n_W^{[l-1]} \times n_C^{[l-1]}$ |
    | Output | $n_H^{[l]} \times n_W^{[l]} \times n_C^{[l]}$ |
    | Each filter | $f^{[l]} \times f^{[l]} \times n_C^{[l-1]}$ |
    | All weights | $f^{[l]} \times f^{[l]} \times n_C^{[l-1]} \times n_C^{[l]}$ |
    | Biases | $1 \times 1 \times 1 \times n_C^{[l]}$ |
    | Activations | $n_H^{[l]} \times n_W^{[l]} \times n_C^{[l]}$ (or $m \times n_H^{[l]} \times n_W^{[l]} \times n_C^{[l]}$ vectorized) |

*   **Output dimension formula:** $n_H^{[l]} = \lfloor \frac{n_H^{[l-1]} + 2p^{[l]} - f^{[l]}}{s^{[l]}} + 1 \rfloor$ (same for width).

### Key Takeaways
1.  Conv layer = convolution + bias + ReLU.
2.  Parameter count is independent of input size — a huge advantage over FC layers.
3.  10 filters of 3×3×3 = only 280 parameters regardless of image size.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Conv Layer** | Convolution → add bias → ReLU → output activation. | طي → إضافة انحياز → ReLU → تنشيط الناتج. |
| **Parameter Independence** | Number of parameters depends on filter size and count, NOT input size. | عدد المعاملات يعتمد على حجم وعدد المرشحات، وليس حجم المدخل. |
| **Parameter Count** | Per filter: $f \times f \times n_C^{[l-1]} + 1$. Total: that $\times n_C^{[l]}$. | لكل مرشح: $f \times f \times n_C^{[l-1]} + 1$. الإجمالي: ذلك $\times n_C^{[l]}$. |
| **Analogy to NN** | Filters = $W$, convolution = linear operation, followed by bias + activation. | المرشحات = $W$، الطي = عملية خطية، يليها انحياز + تنشيط. |

---

## Lecture 8: Simple Convolutional Network Example

### Detailed Lecture Summary
*   **Example Architecture (Cat Classifier):**
    *   Input: **39×39×3** image.
    *   **Layer 1 (Conv):** $f=3, s=1, p=0$, 10 filters → output: **37×37×10**.
    *   **Layer 2 (Conv):** $f=5, s=2, p=0$, 20 filters → output: **17×17×20**.
    *   **Layer 3 (Conv):** $f=5, s=2, p=0$, 40 filters → output: **7×7×40**.
    *   **Flatten:** 7×7×40 = **1,960** units → unroll into a vector.
    *   **Output:** Feed into logistic regression or softmax.
*   **Common CNN Pattern:**
    *   **Spatial dimensions ($n_H, n_W$) decrease** as you go deeper: 39 → 37 → 17 → 7.
    *   **Number of channels ($n_C$) increases** as you go deeper: 3 → 10 → 20 → 40.
*   **Three Types of Layers:**
    1.  **CONV** — Convolutional layer.
    2.  **POOL** — Pooling layer (next lecture).
    3.  **FC** — Fully Connected layer.

### Key Takeaways
1.  Typical CNN: spatial dimensions shrink, channel count grows with depth.
2.  After conv layers, flatten + FC/softmax for classification.
3.  Three layer types: CONV, POOL, FC.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Spatial Shrinking** | $n_H, n_W$ decrease deeper in the network. | $n_H, n_W$ تتناقص مع عمق الشبكة. |
| **Channel Growth** | $n_C$ increases deeper in the network. | $n_C$ تزداد مع عمق الشبكة. |
| **Flatten + Classify** | Unroll final volume into a vector → softmax/logistic. | فرد الحجم النهائي إلى متجه → softmax/logistic. |
| **Layer Types** | CONV, POOL, FC. | CONV, POOL, FC. |

---

## Lecture 9: Pooling Layers

### Detailed Lecture Summary
*   **Purpose:** Reduce spatial dimensions, speed computation, make features more robust.
*   **Max Pooling:**
    *   Divide input into regions, take the **maximum** value from each region.
    *   Example: 4×4 input, $f=2, s=2$ → 2×2 output. Each quadrant outputs its max.
    *   **Intuition:** If a feature (e.g., vertical edge) is detected anywhere in a region, the max preserves a high activation. If not detected, max is small.
*   **Larger Example:** 5×5 input, $f=3, s=1$ → 3×3 output. Same $\lfloor \frac{n+2p-f}{s}+1 \rfloor$ formula works.
*   **Max Pooling on 3D Volumes:** Applied **independently** to each channel.
    *   5×5×2 input, $f=3, s=1$ → **3×3×2** output. Number of channels stays the same.
*   **Average Pooling:**
    *   Same as max pooling but takes the **average** instead of max.
    *   Rarely used, except: at the very end of deep networks to collapse spatial dimensions (e.g., 7×7×1000 → 1×1×1000).
*   **Key Properties:**
    *   **No learnable parameters** — just hyperparameters $f$ and $s$.
    *   Common hyperparameters: $f=2, s=2$ (halves spatial dimensions) or $f=3, s=2$.
    *   Padding is almost never used with pooling ($p=0$).

### Key Takeaways
1.  Max pooling takes the max of each region — no parameters to learn.
2.  Pooling preserves channel count: $n_C^{\text{out}} = n_C^{\text{in}}$.
3.  Common: $f=2, s=2$ halves $n_H$ and $n_W$. Average pooling is rare except for final global pooling.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Max Pooling** | Take max from each $f \times f$ region. No learnable params. | أخذ الحد الأقصى من كل منطقة $f \times f$. بدون معاملات قابلة للتعلم. |
| **Average Pooling** | Take average from each region. Rarely used except at the end. | أخذ المتوسط من كل منطقة. نادر الاستخدام إلا في النهاية. |
| **Channel Preservation** | Pooling doesn't change $n_C$. | التجميع لا يغيّر $n_C$. |
| **Common Hyperparams** | $f=2, s=2$ (halves spatial dims) or $f=3, s=2$. | $f=2, s=2$ (تنصيف الأبعاد المكانية) أو $f=3, s=2$. |
| **No Parameters** | Fixed computation; nothing for backprop to learn. | حساب ثابت؛ لا شيء للانتشار العكسي ليتعلمه. |

---

## Lecture 10: CNN Example (LeNet-5 Inspired)

### Detailed Lecture Summary
*   **Full Architecture (Handwritten Digit Recognition — inspired by LeNet-5):**

    | Layer | Config | Output Shape | Parameters |
    | :--- | :--- | :--- | :--- |
    | Input | — | 32×32×3 | 0 |
    | **Conv1** | $f=5, s=1$, 6 filters | 28×28×6 | 156 |
    | **Pool1** | Max pool $f=2, s=2$ | 14×14×6 | 0 |
    | **Conv2** | $f=5, s=1$, 16 filters | 10×10×16 | 416 |
    | **Pool2** | Max pool $f=2, s=2$ | 5×5×16 | 0 |
    | **Flatten** | — | 400×1 | 0 |
    | **FC3** | 120 units | 120×1 | 48,120 |
    | **FC4** | 84 units | 84×1 | 10,164 |
    | **Softmax** | 10 classes | 10×1 | 850 |

*   **Layer Counting Convention:** Conv + Pool together = one "layer" (because pool has no weights). So Conv1 + Pool1 = Layer 1.
*   **Observations:**
    1.  **Pooling layers have no parameters.**
    2.  **Conv layers have relatively few parameters.**
    3.  **Most parameters are in the FC layers** (FC3: 48,120 params from 400→120).
    4.  **Activation size gradually decreases:** 3,072 → 4,704 → 1,176 → 1,600 → 400 → 120 → 84 → 10. Too rapid a decrease hurts performance.
*   **Common Design Pattern:** CONV → POOL → CONV → POOL → … → Flatten → FC → FC → Softmax.
*   **Practical Advice:** Don't invent hyperparameters from scratch — use architectures that worked well in published research.

### Key Takeaways
1.  Typical CNN: alternating CONV + POOL layers, then FC layers, then softmax.
2.  Most parameters live in FC layers, not conv layers.
3.  Activation size should decrease gradually through the network.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **LeNet-5 Pattern** | CONV→POOL→CONV→POOL→FC→FC→Softmax. | CONV→POOL→CONV→POOL→FC→FC→Softmax. |
| **Layer Counting** | Conv + Pool = 1 layer (pool has no weights). | Conv + Pool = طبقة واحدة (التجميع بدون أوزان). |
| **Parameter Distribution** | Conv layers: few params. FC layers: most params. | طبقات الطي: معاملات قليلة. طبقات متصلة بالكامل: معظم المعاملات. |
| **Activation Trend** | Gradually decreases through the network. | تتناقص تدريجياً عبر الشبكة. |

---

## Lecture 11: Why Convolutions?

### Detailed Lecture Summary
*   **Two Advantages of Convolutions over Fully Connected Layers:**

    **1. Parameter Sharing:**
    *   A feature detector (e.g., vertical edge filter) that's useful in one part of the image is likely useful in other parts too.
    *   The same filter weights are applied across all positions → dramatically fewer parameters.
    *   Example: 32×32×3 → Conv layer with 6 filters (5×5) → 28×28×6. A fully connected approach would need $3{,}072 \times 4{,}704 \approx $ **14 million** parameters. The conv layer needs only $26 \times 6 = $ **156 parameters**.

    **2. Sparsity of Connections:**
    *   Each output value depends only on a small local region ($f \times f$) of the input, not all input pixels.
    *   Example: In a 3×3 convolution on a 6×6 image, each output depends on only 9 out of 36 input values.

*   **Translation Invariance:** Because the same filter is applied everywhere, a cat shifted a few pixels still produces similar features → same classification.
*   **Training a ConvNet:**
    *   Given labeled training set: $(x^{(1)}, y^{(1)}), \ldots, (x^{(m)}, y^{(m)})$.
    *   Define cost: $J = \frac{1}{m} \sum_{i=1}^{m} \mathcal{L}(\hat{y}^{(i)}, y^{(i)})$.
    *   Optimize with gradient descent (or Adam, RMSprop, etc.) to learn all $W$ and $b$ parameters.

### Key Takeaways
1.  **Parameter sharing:** Same filter everywhere → 156 params vs. 14M for FC.
2.  **Sparsity:** Each output depends on a small local patch, not the entire input.
3.  **Translation invariance:** Shared filters make CNNs robust to spatial shifts.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Parameter Sharing** | Same filter reused at every position → far fewer parameters. | نفس المرشح يُعاد استخدامه في كل موضع → معاملات أقل بكثير. |
| **Sparsity of Connections** | Each output depends on only $f \times f$ input values. | كل ناتج يعتمد فقط على $f \times f$ قيم مدخلة. |
| **Translation Invariance** | Shifted objects produce similar features → robust classification. | الكائنات المنزاحة تنتج ميزات مشابهة → تصنيف أقوى. |
| **156 vs. 14M** | Conv: 156 params. FC equivalent: ~14M params. Same task. | الطي: 156 معاملة. المتصلة بالكامل: ~14 مليون معاملة. نفس المهمة. |
| **Training** | Standard cost $J$ + gradient descent on all conv & FC parameters. | دالة تكلفة $J$ قياسية + نزول التدرج على جميع معاملات الطي والطبقات المتصلة. |

---

# Overall Summary

## Course 4, Week 1 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | Computer Vision | CV problems (classification, detection, style transfer) need CNNs because FC layers are infeasible for large images. |
| 2 | Edge Detection | Convolution = slide a filter over an image, element-wise multiply + sum. Detects edges. |
| 3 | More Edge Detection | Light→dark vs. dark→light edges; Sobel/Scharr filters; **learn filters via backprop**. |
| 4 | Padding | Pad with zeros to prevent shrinking. Valid ($p=0$) vs. Same ($p=\frac{f-1}{2}$). Filter size $f$ is odd. |
| 5 | Strided Convolutions | Stride $s$ controls step size. Output: $\lfloor \frac{n+2p-f}{s}+1 \rfloor$. DL "convolution" = cross-correlation (no flip). |
| 6 | Convolutions Over Volume | 3D input × 3D filter (channels must match). Multiple filters → stack outputs. |
| 7 | One Conv Layer | Conv + bias + ReLU. Parameters independent of input size. 10 filters (3×3×3) = 280 params. |
| 8 | Simple ConvNet | Spatial dims shrink, channels grow. Flatten → FC → softmax. Three layer types: CONV, POOL, FC. |
| 9 | Pooling Layers | Max pooling (common) / Average pooling (rare). No learnable parameters. $f=2, s=2$ halves dims. |
| 10 | CNN Example | LeNet-5 inspired. Conv+Pool→Conv+Pool→FC→FC→Softmax. Most params in FC layers. |
| 11 | Why Convolutions | Parameter sharing + sparsity of connections → far fewer params. Translation invariance. Train with standard gradient descent. |