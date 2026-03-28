# Deep Learning Specialization — Course 4, Week 2: Deep Convolutional Models — Case Studies

## Key Terminology Glossary

> Quick-reference definitions for every specialized term introduced or assumed in this week. Terms are grouped by topic and ordered by first appearance.

### Architecture & Layer Types

| Term | Definition |
| :--- | :--- |
| **Convolutional Layer (Conv)** | A layer that slides a small filter (e.g., 3×3) across the input, computing element-wise products + sum at each position. Learns spatial features (edges, textures, shapes) with far fewer parameters than a fully connected layer. |
| **Fully Connected Layer (FC)** | A layer where every neuron is connected to every activation from the previous layer. Used at the end of CNNs to map learned features to class scores. E.g., a 400→120 FC layer has $400 \times 120 + 120 = 48{,}120$ parameters. |
| **Pooling Layer** | Reduces spatial dimensions ($n_H, n_W$) by summarizing a region into a single value. Has **no learnable parameters** — only hyperparameters $f$ (filter size) and $s$ (stride). |
| **Max Pooling** | Pooling that takes the **maximum** value in each $f \times f$ region. Preserves the strongest activation (e.g., "was an edge detected anywhere in this region?"). Common: $f=2, s=2$ halves spatial dims. |
| **Average Pooling** | Pooling that takes the **mean** value in each $f \times f$ region. Rarely used in hidden layers; occasionally used as **Global Average Pooling** at the very end of a network to collapse (e.g.) 7×7×512 → 1×1×512 before the classifier. |
| **Softmax Layer** | The final layer for multi-class classification. Converts a vector of raw scores (logits) into a probability distribution that sums to 1. E.g., for 1000 ImageNet classes, softmax outputs $P(\text{class}_i)$ for $i=1\ldots1000$. |
| **Flatten** | Reshaping a 3D volume (e.g., 5×5×16 = 400 values) into a 1D vector so it can be fed into a fully connected layer. No learnable parameters; just a reshape operation. |
| **Bottleneck Layer** | A layer that temporarily **reduces the number of channels** (like the narrow neck of a bottle) to lower computational cost before a more expensive operation. E.g., using a 1×1 conv to go from 192 → 16 channels before a 5×5 conv. |
| **1×1 Convolution (Network in Network)** | A convolution with a 1×1×$n_C$ filter. Acts as a **per-pixel fully connected layer** across all channels. Used to: (a) shrink channel count (bottleneck), (b) add non-linearity, (c) mix channel information without changing spatial dims. E.g., 28×28×192 with 32 filters of 1×1×192 → 28×28×32. |

### Activation Functions

| Term | Definition |
| :--- | :--- |
| **ReLU (Rectified Linear Unit)** | $g(z) = \max(0, z)$. The most common activation in modern CNNs. Outputs 0 for negative inputs, passes positive inputs unchanged. Advantages: fast to compute, reduces vanishing gradient problem. |
| **Sigmoid** | $\sigma(z) = \frac{1}{1+e^{-z}}$, outputs in $(0, 1)$. Used historically in LeNet-5. Problem: gradients approach 0 for large $|z|$ (vanishing gradient), and outputs are not zero-centered. Replaced by ReLU in modern networks. |
| **Tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$, outputs in $(-1, 1)$. Zero-centered (better than sigmoid) but still suffers from vanishing gradients for large $|z|$. Used in LeNet-5 era. |
| **ReLU6** | $\min(\max(0, z), 6)$. A capped version of ReLU used in MobileNet V2. Clips activations at 6 to improve numerical stability on low-precision hardware (e.g., mobile devices). |

### Convolution Concepts

| Term | Definition |
| :--- | :--- |
| **Same Convolution (Same Padding)** | Padding the input so the output has the **same** spatial dimensions as the input. Requires $p = \frac{f-1}{2}$. E.g., 28×28 input with 3×3 filter and $p=1$ → 28×28 output. |
| **Valid Convolution** | No padding ($p=0$). Output shrinks: $(n - f + 1) \times (n - f + 1)$. E.g., 32×32 with 5×5 filter → 28×28. |
| **Stride ($s$)** | How many pixels the filter shifts at each step. Larger stride → smaller output. Output size: $\lfloor \frac{n + 2p - f}{s} + 1 \rfloor$. |
| **Channel Concatenation** | Stacking multiple output volumes along the channel axis. E.g., if four parallel paths produce 28×28×64, 28×28×128, 28×28×32, 28×28×32 → concatenated output is 28×28×256. Used in Inception modules. |
| **Depthwise Separable Convolution** | A factored convolution in two steps: (1) **depthwise** — one $f \times f$ filter per input channel, applied independently (no cross-channel mixing); (2) **pointwise** — 1×1 conv to mix channels and set output depth. Same result as normal conv but ~10× cheaper. |

### Training & Optimization Concepts

| Term | Definition |
| :--- | :--- |
| **Vanishing Gradients** | In very deep networks, gradients shrink exponentially as they propagate backward through many layers, making early-layer weights barely update. Result: the network stops learning. This is the main reason plain networks degrade with depth. |
| **Exploding Gradients** | The opposite: gradients grow exponentially during backpropagation, causing weight updates to be huge and training to diverge (loss → ∞). |
| **L2 Regularization (Weight Decay)** | Adds a penalty $\frac{\lambda}{2} \|W\|^2$ to the loss function, encouraging weights to stay small. In ResNets, this tendency of $W \to 0$ is what makes the identity function easy to learn via skip connections. |
| **Identity Function** | **[EXTRA]** A function whose output is exactly the same as its input: $f(x) = x$. Simple example: if the input vector is $[3, 7, -2]$, the identity function outputs $[3, 7, -2]$ — nothing changes. **Why it matters in ResNets:** if a residual block's weights $W \approx 0$, the skip connection causes $a^{[l+2]} = g(a^{[l]}) = a^{[l]}$ — the block passes its input through unchanged. This means adding a residual block can **at worst** do nothing (identity), so it can never hurt. In plain networks without skip connections, learning $W$ values that produce the identity is much harder because the network must learn $W = I$ (the identity matrix) exactly, which gradient descent rarely achieves — so extra layers often make things worse. |
| **Overfitting** | When a model learns noise/details specific to the training set and fails to generalize to unseen data. Signs: high training accuracy but low validation accuracy. Mitigated by regularization, data augmentation, dropout, etc. |
| **Transfer Learning** | Reusing a model pre-trained on a large dataset (e.g., ImageNet's 1.2M images) as the starting point for a different task. Instead of training from scratch, you **fine-tune** the pre-trained weights on your smaller dataset. |
| **Fine-Tuning** | Continuing training of a pre-trained model on a new dataset, typically with a small learning rate. May involve training all layers (large new dataset) or only the last few layers (small new dataset). |
| **Freezing Layers** | Setting specific layers' weights to non-trainable during fine-tuning — their values stay fixed at the pre-trained values. E.g., freeze the first 15 conv layers of VGG-16 and only train the last FC layers. This is done when you have limited data and want to prevent overfitting the early feature detectors. |
| **Ensembling** | Training 3–15 networks independently (different random initializations or architectures) and **averaging** their predictions at test time. Typically improves accuracy by 1–2% but multiplies inference cost. E.g., train 5 ResNets, average their softmax outputs. Common in competitions, rarely used in production. |
| **Multi-crop at Test Time** | Running the classifier on multiple augmented versions (crops, flips) of a single test image and averaging the predictions. E.g., 10-crop: center + 4 corners + their horizontal flips → 10 predictions averaged. Boosts accuracy without retraining. |
| **Data Augmentation** | Artificially expanding the training set by applying label-preserving transformations to existing images. Reduces overfitting by exposing the model to more visual variation. Common transforms: mirroring, random cropping, color shifting. |

### Normalization & Regularization Techniques

| Term | Definition |
| :--- | :--- |
| **Local Response Normalization (LRN)** | A normalization technique from AlexNet. At each spatial position $(x, y)$, it normalizes a channel's activation by dividing by the sum of squared activations from neighboring channels at the same position. E.g., for channel $i$ at position $(x,y)$: $b_{x,y}^i = a_{x,y}^i / \big(k + \alpha \sum_{j=\max(0,i-n/2)}^{\min(N-1,i+n/2)} (a_{x,y}^j)^2 \big)^\beta$. **Intuition:** prevents any single channel from dominating by looking at the same pixel across, say, 5 neighboring channels and scaling down if the activation is large relative to its neighbors. **Not used today** — Batch Normalization works better. |
| **Batch Normalization (BatchNorm)** | Normalizes each layer's inputs to have zero mean and unit variance across a mini-batch, then applies learned scale ($\gamma$) and shift ($\beta$). Stabilizes and accelerates training. The modern replacement for LRN. *(Not discussed this week but frequently used in all architectures mentioned.)* |

### Specific Architecture Terms

| Term | Definition |
| :--- | :--- |
| **Residual Block** | A building block of ResNets. Two (or three) conv layers with a **skip connection** that adds the input directly to the output before the final ReLU: $a^{[l+2]} = g(z^{[l+2]} + a^{[l]})$. Enables very deep training. |
| **Skip / Shortcut Connection** | A direct wiring from an earlier layer's activation to a later layer, bypassing one or more intermediate layers. The earlier activation is **added** (element-wise) to the later layer's pre-activation. Core mechanism of ResNets. |
| **Plain Network** | A standard neural network **without** skip connections. In the ResNet paper, "plain" networks were the baseline to compare against. These degrade with depth due to vanishing gradients. |
| **Inception Module** | A block that applies multiple filter sizes (1×1, 3×3, 5×5) and pooling **in parallel**, then concatenates all outputs along the channel axis. Uses 1×1 bottlenecks before large filters to control cost. |
| **Depthwise Convolution** | The first step of depthwise separable convolution. Applies one $f \times f$ filter to each input channel **independently** — no mixing between channels. Output has the same number of channels as input. |
| **Pointwise Convolution** | The second step of depthwise separable convolution. A 1×1 convolution that mixes information across channels and sets the desired output channel count. |
| **Inverted Residual (MobileNet V2)** | The bottleneck block of MobileNet V2. "Inverted" because — unlike traditional bottlenecks that compress then expand — it **expands** first (6× channels via 1×1 conv), does depthwise conv, then **projects** back down (1×1 conv). The skip connection is on the narrow (compressed) side. |
| **Expansion Layer** | The first 1×1 conv in a MobileNet V2 block that increases the channel count (typically by 6×) to enable richer computation inside the block. |
| **Projection Layer** | The final 1×1 conv in a MobileNet V2 block that reduces channels back down to a small dimension, keeping inter-block memory low. |
| **Compound Scaling (EfficientNet)** | Scaling a network's **resolution** ($r$), **depth** ($d$), and **width** ($w$) simultaneously using a fixed ratio, rather than scaling only one dimension. EfficientNet uses a grid search to find the optimal ratio, then scales uniformly. |

### Datasets & Benchmarks

| Term | Definition |
| :--- | :--- |
| **ImageNet** | A large-scale image classification dataset with ~1.2 million training images across 1,000 object categories (e.g., dog breeds, vehicles, household objects). The standard benchmark for evaluating CNN architectures. AlexNet's 2012 win on ImageNet is considered the catalyst of the deep learning revolution in CV. |
| **ILSVRC (ImageNet Large Scale Visual Recognition Challenge)** | The annual competition (2010–2017) using ImageNet. Winning architectures: AlexNet (2012), VGG (2014 runner-up), GoogLeNet/Inception (2014 winner), ResNet (2015 winner). |

### Data Augmentation Techniques

| Term | Definition |
| :--- | :--- |
| **Mirroring (Horizontal Flip)** | Flipping an image left-to-right. A cat facing left becomes a cat facing right — still a valid training example. Effectively doubles dataset size. |
| **Random Cropping** | Extracting random sub-regions from the training image. E.g., from a 256×256 image, randomly crop 224×224 patches. Each crop is a slightly different view of the same object, teaching the model position invariance. |
| **Color Shifting / Color Jittering** | Adding small random values to the R, G, B channels. E.g., (+20, −20, +20) makes the image slightly more red/blue and less green. Teaches the model to be robust to lighting changes. |
| **PCA Color Augmentation** | A sophisticated color shift method (from AlexNet paper). Computes the principal components of the RGB pixel values across the dataset, then adds random multiples of these components to each image. This shifts colors along the natural color variation of the dataset rather than randomly. |

---

## Lecture 1: Why Look at Case Studies?

### Detailed Lecture Summary
*   **Why study existing architectures?**
    *   Last week covered the basic building blocks (conv, pooling, FC layers). This week focuses on how to **assemble** them into effective networks.
    *   Reading other people's architectures = reading other people's code — builds intuition.
    *   Architectures that work well on one CV task **often transfer** to other tasks (e.g., from cat recognition to self-driving cars).
*   **Week Outline:**
    *   **Classic networks:** LeNet-5, AlexNet, VGG-16.
    *   **ResNet** (Residual Networks) — enables training of very deep networks (152+ layers).
    *   **Inception network** — uses parallel filter paths.
*   **Cross-fertilization:** Ideas from CV architectures (ResNet, Inception) are making their way into other disciplines.

### Key Takeaways
1.  Studying published architectures is the best way to gain ConvNet design intuition.
2.  Architectures transfer across tasks — reuse what works.
3.  This week covers LeNet-5, AlexNet, VGG, ResNet, Inception, MobileNet, and EfficientNet.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Why Case Studies** | Learn by reading successful architectures, like reading other people's code. | التعلم بقراءة بنيات ناجحة، كقراءة أكواد الآخرين. |
| **Transfer Across Tasks** | Architecture good at one CV task often works on others. | البنية الجيدة لمهمة رؤية حاسوبية غالباً تعمل لمهام أخرى. |
| **Week Topics** | Classic nets (LeNet-5, AlexNet, VGG), ResNet, Inception, MobileNet, EfficientNet. | الشبكات الكلاسيكية (LeNet-5, AlexNet, VGG)، ResNet، Inception، MobileNet، EfficientNet. |

---

## Lecture 2: Classic Networks

### Detailed Lecture Summary

#### LeNet-5 *(Slides 4)*
*   **Goal:** Recognize handwritten digits (grayscale 32×32×1 images).
*   **Architecture:**

    | Layer | Config | Output Shape |
    | :--- | :--- | :--- |
    | Input | — | 32×32×1 |
    | Conv1 | 6 filters, 5×5, $s=1$, no padding | 28×28×6 |
    | Avg Pool1 | $f=2, s=2$ | 14×14×6 |
    | Conv2 | 16 filters, 5×5, $s=1$, no padding | 10×10×16 |
    | Avg Pool2 | $f=2, s=2$ | 5×5×16 |
    | Flatten | — | 400 |
    | FC1 | 120 units | 120 |
    | FC2 | 84 units | 84 |
    | Output | 10 classes (softmax in modern version) | 10 |

*   **~60,000 parameters** — small by modern standards.
*   **Patterns still used today:**
    *   Height/width **decrease** as you go deeper: 32 → 28 → 14 → 10 → 5.
    *   Channels **increase**: 1 → 6 → 16.
    *   Common arrangement: CONV → POOL → CONV → POOL → FC → FC → Output.
*   **Historical notes:**
    *   Used **sigmoid** ($\sigma(z)=\frac{1}{1+e^{-z}}$) and **tanh** activations instead of ReLU — these older activations suffer from vanishing gradients for large inputs.
    *   Filters didn't look at all channels (a cost-saving trick obsolete today).
    *   Applied a nonlinearity (sigmoid) **after** pooling — unusual by modern standards.
    *   Paper sections 2–3 are most relevant.
*   [LeCun et al., 1998. *Gradient-based learning applied to document recognition*]

#### AlexNet *(Slide 5)*
*   **Input:** 227×227×3 (paper says 224, but 227 makes the math work).
*   **Architecture:**

    | Layer | Config | Output Shape |
    | :--- | :--- | :--- |
    | Input | — | 227×227×3 |
    | Conv1 | 96 filters, 11×11, $s=4$ | 55×55×96 |
    | Max Pool1 | $f=3, s=2$ | 27×27×96 |
    | Conv2 | 256 filters, 5×5, same | 27×27×256 |
    | Max Pool2 | $f=3, s=2$ | 13×13×256 |
    | Conv3 | 384 filters, 3×3, same | 13×13×384 |
    | Conv4 | 384 filters, 3×3, same | 13×13×384 |
    | Conv5 | 256 filters, 3×3, same | 13×13×256 |
    | Max Pool3 | $f=3, s=2$ | 6×6×256 |
    | Flatten | — | 9216 |
    | FC1 | 4096 units | 4096 |
    | FC2 | 4096 units | 4096 |
    | Softmax | 1000 classes | 1000 |

*   **~60 million parameters** — 1000× bigger than LeNet-5.
*   **Key advances over LeNet-5:**
    *   **ReLU activation** ($g(z) = \max(0,z)$) — faster training and less vanishing gradient than sigmoid/tanh.
    *   Trained on **ImageNet** — a massive dataset of ~1.2 million labeled images across 1,000 categories (e.g., golden retriever, sports car, coffee mug). This scale of data was key to AlexNet's success.
*   **Historical notes:**
    *   Split across **2 GPUs** — each GPU processed half the channels; they communicated at certain layers. A workaround for limited GPU memory at the time.
    *   Used **Local Response Normalization (LRN):** At each spatial position $(x,y)$, LRN normalizes a channel's activation relative to its neighboring channels. For example, if channel 50 at position $(x,y)$ has a very high activation but channels 48–52 are mostly quiet, LRN boosts channel 50; if all neighbors are also high, LRN dampens them all. **Intuition:** "lateral inhibition" — don't let too many channels fire strongly at the same location. **Not used today** — Batch Normalization is superior.
*   **Impact:** This paper convinced the CV community that deep learning works. One of the easier classic papers to read.
*   [Krizhevsky et al., 2012. *ImageNet classification with deep convolutional neural networks*]

#### VGG-16 *(Slide 6)*
*   **Key simplification:** Only 3×3 convolutions ($s=1$, same padding) and 2×2 max pooling ($s=2$).
*   **Architecture:**

    | Stage | Config | Output Shape |
    | :--- | :--- | :--- |
    | Input | — | 224×224×3 |
    | [Conv 64] ×2 | 3×3, same | 224×224×64 |
    | Pool | 2×2, $s=2$ | 112×112×64 |
    | [Conv 128] ×2 | 3×3, same | 112×112×128 |
    | Pool | 2×2, $s=2$ | 56×56×128 |
    | [Conv 256] ×3 | 3×3, same | 56×56×256 |
    | Pool | 2×2, $s=2$ | 28×28×256 |
    | [Conv 512] ×3 | 3×3, same | 28×28×512 |
    | Pool | 2×2, $s=2$ | 14×14×512 |
    | [Conv 512] ×3 | 3×3, same | 14×14×512 |
    | Pool | 2×2, $s=2$ | 7×7×512 |
    | FC | 4096 units | 4096 |
    | FC | 4096 units | 4096 |
    | Softmax | 1000 classes | 1000 |

*   **~138 million parameters.**
*   **"16"** in VGG-16 = 16 layers with weights (13 conv + 3 FC).
*   **Appealing patterns:**
    *   Spatial dims halve at each pool: 224 → 112 → 56 → 28 → 14 → 7.
    *   Channels roughly **double** at each conv stage: 64 → 128 → 256 → 512.
*   VGG-19 exists (slightly bigger) but VGG-16 performs nearly as well.
*   [Simonyan & Zisserman, 2015. *Very deep convolutional networks for large-scale image recognition*]

### Key Takeaways
1.  **LeNet-5** (60K params): pioneered CONV→POOL→FC pattern; used avg pooling and sigmoid/tanh.
2.  **AlexNet** (60M params): similar to LeNet but 1000× bigger; introduced ReLU; trained on ImageNet; convinced CV community that DL works.
3.  **VGG-16** (138M params): simplified design (only 3×3 conv + 2×2 pool); systematic doubling of channels; very uniform architecture.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **LeNet-5** | 32×32×1 input, ~60K params. Conv→AvgPool→Conv→AvgPool→FC→FC→Output. | مدخل 32×32×1، ~60 ألف معامل. Conv→AvgPool→Conv→AvgPool→FC→FC→ناتج. |
| **AlexNet** | 227×227×3 input, ~60M params. ReLU, ImageNet, convinced CV community. | مدخل 227×227×3، ~60 مليون معامل. ReLU، ImageNet، أقنع مجتمع الرؤية الحاسوبية. |
| **VGG-16** | Only 3×3 conv + 2×2 pool. ~138M params. Channels double: 64→128→256→512. | فقط conv 3×3 + pool 2×2. ~138 مليون معامل. القنوات تتضاعف: 64→128→256→512. |
| **Common Pattern** | Spatial dims decrease, channels increase with depth. CONV→POOL→FC→Softmax. | الأبعاد المكانية تتناقص، القنوات تزداد مع العمق. CONV→POOL→FC→Softmax. |

---

## Lecture 3: Residual Networks (ResNets)

### Detailed Lecture Summary
*   **Problem:** Very deep **plain networks** (networks without skip connections) are hard to train due to **vanishing/exploding gradients**: *(Slide 9)*
    *   **Vanishing gradients:** Gradients shrink exponentially as they backpropagate through many layers → early layers barely learn. E.g., in a 50-layer plain network, the gradient at layer 1 may be $10^{-15}$ times what it was at layer 50.
    *   **Exploding gradients:** The opposite — gradients grow exponentially, causing huge unstable weight updates.
    *   **Empirical effect:** Training error first decreases, then **increases** as layers increase — deeper is worse.
*   **Solution — Skip Connections (Shortcut Connections):** Take activation $a^{[l]}$ and feed it directly to a layer deeper in the network, **bypassing** intermediate layers. *(Slide 8)*
*   **Residual Block:** *(Slide 8)*
    *   **Main path (without skip):**
        *   $z^{[l+1]} = W^{[l+1]} a^{[l]} + b^{[l+1]}$
        *   $a^{[l+1]} = g(z^{[l+1]})$
        *   $z^{[l+2]} = W^{[l+2]} a^{[l+1]} + b^{[l+2]}$
        *   $a^{[l+2]} = g(z^{[l+2]})$
    *   **With skip connection:**
        *   $a^{[l+2]} = g(z^{[l+2]} + a^{[l]})$ — the input $a^{[l]}$ is **added** before the ReLU.
    *   The shortcut skips ~2 layers. Also called a **skip connection**.
*   **Building a ResNet:** Stack many residual blocks together. A plain network + skip connections every 2 layers = ResNet.
*   **Empirical result:** *(Slide 9)*
    *   Plain network: training error decreases then increases with more layers.
    *   ResNet: training error **keeps decreasing** even with 100+ layers.
*   [He et al., 2015. *Deep residual networks for image recognition*]

### Key Takeaways
1.  Residual block: $a^{[l+2]} = g(z^{[l+2]} + a^{[l]})$ — shortcut adds input before ReLU.
2.  ResNets allow training of 100+ layer networks by solving the vanishing gradient problem.
3.  Plain networks degrade with depth; ResNets don't.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Residual Block** | $a^{[l+2]} = g(z^{[l+2]} + a^{[l]})$. Skip connection adds $a^{[l]}$ before ReLU. | $a^{[l+2]} = g(z^{[l+2]} + a^{[l]})$. الاتصال القافز يضيف $a^{[l]}$ قبل ReLU. |
| **Skip / Shortcut Connection** | Feeds activation from earlier layer directly to a deeper layer. | يغذي التنشيط من طبقة سابقة مباشرةً إلى طبقة أعمق. |
| **Plain Network Problem** | Training error increases when network is too deep. | خطأ التدريب يزداد عندما تكون الشبكة عميقة جداً. |
| **ResNet Advantage** | Training error keeps decreasing even with 100+ layers. | خطأ التدريب يستمر بالانخفاض حتى مع أكثر من 100 طبقة. |

---

## Lecture 4: Why ResNets Work

### Detailed Lecture Summary
*   **Identity function is easy to learn:** *(Slide 11)*
    *   **[EXTRA] What is the identity function?** The identity function outputs exactly what it receives: $f(x) = x$. For example, if a layer's input is the vector $[0.5,\; 1.2,\; 0.0,\; 3.8]$, the identity function outputs $[0.5,\; 1.2,\; 0.0,\; 3.8]$ — nothing is changed. In matrix form, this is equivalent to multiplying by the **identity matrix** $I$ (ones on the diagonal, zeros elsewhere): $I \cdot x = x$.
    *   Consider adding two extra layers (a residual block) to a network that outputs $a^{[l]}$.
    *   With the skip connection: $a^{[l+2]} = g(W^{[l+2]} a^{[l+1]} + b^{[l+2]} + a^{[l]})$.
    *   If $W^{[l+2]} \approx 0$ and $b^{[l+2]} \approx 0$ (e.g., due to **L2 regularization / weight decay** — a technique that adds $\frac{\lambda}{2}\|W\|^2$ penalty to the loss, pushing weights toward zero), then $a^{[l+2]} = g(0 + 0 + a^{[l]}) = g(a^{[l]}) = a^{[l]}$ (since ReLU of a non-negative value = itself).
    *   **Concrete example:** Suppose $a^{[l]} = [0.5,\; 1.2,\; 0.0,\; 3.8]$. If $W \approx 0$, the residual block computes $g([0.5,\; 1.2,\; 0.0,\; 3.8]) = [0.5,\; 1.2,\; 0.0,\; 3.8]$ — the input passes through unchanged. The block learned the identity.
    *   So the residual block can easily learn the **identity function** — adding it **doesn't hurt** performance.
    *   **[EXTRA] Why is this hard without skip connections?** In a plain network, to pass input through unchanged, the layer must learn $W = I$ (identity matrix) and $b = 0$ exactly. For a 256×256 weight matrix, that means learning 65,536 specific values. Gradient descent is unlikely to find this precise solution, so extra layers often learn something slightly wrong → performance degrades.
*   **Why this matters:**
    *   In plain networks, it's very difficult for extra layers to learn even the identity function → performance degrades.
    *   In ResNets, the default behavior is "do nothing" (identity) → **guaranteed not to hurt**, and gradient descent can only improve from there.
*   **Dimension matching:**
    *   Skip connections require $z^{[l+2]}$ and $a^{[l]}$ to have the **same dimension** (you can't add two vectors of different sizes) → heavy use of **same convolutions** (padding so output dims = input dims).
    *   If dimensions differ (e.g., 128-channel input → 256-channel output after pooling): multiply $a^{[l]}$ by a projection matrix $W_s$ of size $256 \times 128$ to match dimensions. $W_s$ can be a **learned** parameter or simply **zero-padding** (append 128 zeros to make 128 → 256).
*   **ResNet on images:** Mostly 3×3 same convolutions; occasional pooling layers require $W_s$ adjustment. Pattern: conv, conv, conv, pool, conv, conv, conv, pool … → FC → softmax.

### Key Takeaways
1.  The skip connection makes the identity function trivial to learn — adding layers can't hurt.
2.  In plain networks, learning identity is hard → extra layers degrade performance.
3.  Same convolutions maintain dimensions for skip connections; $W_s$ matrix handles mismatches.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Identity Function** | If $W \approx 0$: $a^{[l+2]} = g(a^{[l]}) = a^{[l]}$. Easy for ResNet to learn. | إذا $W \approx 0$: $a^{[l+2]} = g(a^{[l]}) = a^{[l]}$. سهلة التعلم لـ ResNet. |
| **"Can't Hurt" Guarantee** | Worst case: block learns identity. Best case: learns something useful. | أسوأ حالة: الكتلة تتعلم الهوية. أفضل حالة: تتعلم شيئاً مفيداً. |
| **Dimension Matching** | Same convolutions preserve dims. If mismatch, use $W_s$ matrix. | الطيات المتماثلة تحفظ الأبعاد. عند عدم التطابق، استخدم مصفوفة $W_s$. |

---

## Lecture 5: Networks in Networks and 1×1 Convolutions

### Detailed Lecture Summary
*   **1×1 Convolution on single-channel input:** Just multiplies every pixel by a number — not useful. *(Slide 13)*
*   **1×1 Convolution on multi-channel input (e.g., 6×6×32):** *(Slide 13)*
    *   Filter: 1×1×32. At each spatial position, takes the element-wise product of 32 channel values with 32 filter weights, sums them, then applies ReLU.
    *   Equivalent to a **fully connected layer applied independently at each pixel** across all channels — imagine a tiny neural network at every pixel that takes 32 inputs (one per channel) and produces one output.
    *   With $n$ different 1×1 filters → like having a small FC layer with $n$ neurons at every pixel. E.g., 64 filters of 1×1×32 → each pixel gets 64 output values → output is 6×6×64.
*   **Use case — Shrinking channels (bottleneck):** *(Slide 14)*
    *   Input: 28×28×192. Use 32 filters of 1×1×192 → output: **28×28×32** (reduced from 192 to 32 channels).
    *   **Key distinction:** Pooling shrinks **spatial** dimensions ($n_H, n_W$); 1×1 convolution shrinks **channel** dimension ($n_C$). They serve complementary roles.
*   **Use case — Adding non-linearity:** Same number of 1×1 filters as input channels → same dimensions, but adds a learned non-linear transformation.
*   Also called **Network in Network** (NiN).
*   [Lin et al., 2013. *Network in network*]

### Key Takeaways
1.  1×1 conv on multi-channel input = fully connected layer per pixel across channels.
2.  Used to shrink channel dimension (bottleneck) or add non-linearity.
3.  Pooling reduces spatial dims; 1×1 conv reduces channel dims.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **1×1 Convolution** | Per-pixel FC layer across channels. Filter: $1 \times 1 \times n_C$. | طبقة متصلة بالكامل لكل بكسل عبر القنوات. المرشح: $1 \times 1 \times n_C$. |
| **Channel Shrinking** | 28×28×192 → 32 filters of 1×1×192 → 28×28×32. | 28×28×192 → 32 مرشح 1×1×192 → 28×28×32. |
| **Adding Non-linearity** | Same $n_C$ in/out; adds a learnable transformation + ReLU. | نفس $n_C$ دخول/خروج؛ يضيف تحويلاً قابلاً للتعلم + ReLU. |
| **Network in Network** | Another name for 1×1 convolution idea. [Lin et al., 2013] | اسم آخر لفكرة الطي 1×1. [Lin et al., 2013] |

---

## Lecture 6: Inception Network Motivation

### Detailed Lecture Summary
*   **Core idea:** Instead of choosing one filter size or pooling, **do them all** and concatenate outputs. *(Slides 15–16)*
*   **Inception module example:** Input: 28×28×192. *(Slide 16)*
    *   1×1 conv → 28×28×64
    *   3×3 conv (same) → 28×28×128
    *   5×5 conv (same) → 28×28×32
    *   Max pool (same padding, $s=1$) → 28×28×32
    *   **Channel concat** → 28×28×256
*   **Computational cost problem:** *(Slide 17)*
    *   Direct 5×5 conv on 28×28×192 with 32 filters: each output needs $5 \times 5 \times 192$ multiplications. Total: $28 \times 28 \times 32 \times 5 \times 5 \times 192 = $ **120 million** multiplications.
*   **Solution — Bottleneck layer (1×1 conv):** *(Slide 18)*
    *   Step 1: 1×1 conv with 16 filters → 28×28×16 (bottleneck). Cost: $28 \times 28 \times 16 \times 192 = $ **2.4M**.
    *   Step 2: 5×5 conv with 32 filters on bottleneck → 28×28×32. Cost: $28 \times 28 \times 32 \times 5 \times 5 \times 16 = $ **10.0M**.
    *   **Total: ~12.4M** — about **10× cheaper** than direct 5×5 conv.
    *   Performance is not significantly hurt by the bottleneck, as long as it's used "within reason."
*   [Szegedy et al., 2014. *Going deeper with convolutions*]

### Key Takeaways
1.  Inception says "do all filter sizes + pooling, then concatenate."
2.  Direct 5×5 on high-channel input is expensive (~120M multiplications).
3.  1×1 bottleneck before 5×5 reduces cost by ~10× (~12.4M) with negligible performance loss.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Inception Idea** | Do 1×1, 3×3, 5×5 conv + pooling in parallel, then concatenate. | تطبيق 1×1، 3×3، 5×5 conv + pooling بالتوازي، ثم تجميع. |
| **Computational Cost** | Direct 5×5 on 28×28×192: ~120M multiplications. | 5×5 مباشر على 28×28×192: ~120 مليون عملية ضرب. |
| **Bottleneck Layer** | 1×1 conv shrinks channels first → then 5×5 conv. Cost: ~12.4M (10× savings). | طي 1×1 يقلص القنوات أولاً → ثم طي 5×5. التكلفة: ~12.4 مليون (توفير 10×). |
| **No Performance Loss** | Shrinking representation via bottleneck doesn't significantly hurt accuracy. | تقليص التمثيل عبر عنق الزجاجة لا يضر الدقة بشكل ملحوظ. |

---

## Lecture 7: Inception Network

### Detailed Lecture Summary
*   **Full Inception Module:** *(Slide 20)*
    *   Input: previous activation (e.g., 28×28×192).
    *   **Path 1:** 1×1 conv → 28×28×64.
    *   **Path 2:** 1×1 conv (bottleneck) → 3×3 conv → 28×28×128.
    *   **Path 3:** 1×1 conv (bottleneck) → 5×5 conv → 28×28×32.
    *   **Path 4:** Max pool (3×3, $s=1$, same) → 1×1 conv (shrink channels) → 28×28×32.
    *   **Channel concatenation:** 64 + 128 + 32 + 32 = **28×28×256** output.
*   **Inception Network (GoogLeNet):** *(Slide 21)*
    *   Stack many inception modules with occasional max pooling layers to change spatial dimensions.
    *   **Side branches (auxiliary classifiers):** At intermediate layers, add auxiliary FC → softmax outputs. These act as **regularizers** — they add extra loss terms that force intermediate features to also be useful for classification, not just the final layer's features. This helps prevent **overfitting** (when a model memorizes training data but fails on new data) by distributing the learning signal throughout the network.
    *   Named **GoogLeNet** as homage to **LeNet**.
    *   Name "Inception" from the movie / meme: "We need to go deeper."
*   **Versions:** Inception V2, V3, V4 exist. Inception + ResNet (skip connections) also works well.
*   [Szegedy et al., 2014. *Going deeper with convolutions*]

### Key Takeaways
1.  Inception module: 4 parallel paths (1×1, 1×1→3×3, 1×1→5×5, pool→1×1) → channel concat.
2.  Side branches with softmax regularize intermediate features.
3.  GoogLeNet = stacked inception modules. Later versions (V2–V4) + ResNet integration.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Inception Module** | 4 parallel paths → channel concat. Bottleneck before 3×3, 5×5, and after pool. | 4 مسارات متوازية → تجميع القنوات. عنق زجاجة قبل 3×3، 5×5، وبعد التجميع. |
| **Side Branches** | Auxiliary softmax at intermediate layers → regularization. | softmax مساعد عند طبقات وسيطة → تنظيم. |
| **GoogLeNet** | Stacked inception modules. Named after LeNet. | وحدات Inception مكدسة. سُميت تيمناً بـ LeNet. |
| **Inception Variants** | V2, V3, V4; Inception + ResNet also effective. | V2، V3، V4؛ Inception + ResNet فعّال أيضاً. |

---

## Lecture 8: MobileNet

### Detailed Lecture Summary
*   **Motivation:** Many neural networks are too expensive for mobile/embedded devices. MobileNet uses **depthwise separable convolutions** for much lower cost. *(Slide 23)*
*   **Normal Convolution Review:** *(Slide 24)*
    *   Input: $n \times n \times n_C$ (e.g., 6×6×3). Filter: $f \times f \times n_C$ (e.g., 3×3×3). With $n_C'$ filters → output: $n_{\text{out}} \times n_{\text{out}} \times n_C'$ (e.g., 4×4×5).
    *   **Cost** = (filter params) × (filter positions) × (num filters) = $f^2 \cdot n_C \cdot n_{\text{out}}^2 \cdot n_C'$.
    *   Example: $3 \times 3 \times 3 \times 4 \times 4 \times 5 = 2{,}160$ multiplications.
*   **Depthwise Separable Convolution** = **Depthwise** + **Pointwise**: *(Slides 25–29)*

    **Step 1 — Depthwise Convolution:** *(Slide 26)*
    *   Filter: $f \times f$ (not $f \times f \times n_C$). One filter **per channel**, applied independently.
    *   Input 6×6×3, filter 3×3 per channel → output 4×4×3 (same $n_C$).
    *   Cost: $f^2 \times n_{\text{out}}^2 \times n_C = 3 \times 3 \times 4 \times 4 \times 3 = 432$.

    **Step 2 — Pointwise Convolution:** *(Slide 28)*
    *   1×1×$n_C$ filter applied $n_C'$ times → output $n_{\text{out}} \times n_{\text{out}} \times n_C'$.
    *   Input 4×4×3, $n_C' = 5$ → output 4×4×5.
    *   Cost: $n_C \times n_{\text{out}}^2 \times n_C' = 3 \times 4 \times 4 \times 5 = 240$.

*   **Total depthwise separable cost:** $432 + 240 = 672$ vs. normal $2{,}160$ → **ratio = 0.31** (~3× cheaper in this small example). *(Slide 30)*
*   **General cost ratio:**

$$\frac{\text{Depthwise Separable}}{\text{Normal}} = \frac{1}{n_C'} + \frac{1}{f^2}$$

*   With typical $n_C' = 512$, $f = 3$: ratio ≈ $\frac{1}{512} + \frac{1}{9} \approx \frac{1}{9}$ → roughly **10× cheaper**.
*   [Howard et al., 2017. *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications*]

### Key Takeaways
1.  Depthwise separable = depthwise conv (per-channel) + pointwise conv (1×1 across channels).
2.  Same input/output dimensions as normal conv, but ~10× cheaper for typical networks.
3.  Cost ratio: $\frac{1}{n_C'} + \frac{1}{f^2}$.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Depthwise Convolution** | One $f \times f$ filter per channel, applied independently. Output channels = input channels. | مرشح $f \times f$ واحد لكل قناة، يُطبق مستقلاً. قنوات الخرج = قنوات الدخل. |
| **Pointwise Convolution** | $1 \times 1 \times n_C$ filters; $n_C'$ of them → changes channel count. | مرشحات $1 \times 1 \times n_C$؛ $n_C'$ منها → تغيير عدد القنوات. |
| **Cost Ratio** | $\frac{1}{n_C'} + \frac{1}{f^2}$. Typically ~$\frac{1}{9}$ (10× cheaper). | $\frac{1}{n_C'} + \frac{1}{f^2}$. عادةً ~$\frac{1}{9}$ (أرخص 10×). |
| **Normal Conv Cost** | $f^2 \cdot n_C \cdot n_{\text{out}}^2 \cdot n_C'$ multiplications. | $f^2 \cdot n_C \cdot n_{\text{out}}^2 \cdot n_C'$ عملية ضرب. |

---

## Lecture 9: MobileNet Architecture

### Detailed Lecture Summary
*   **MobileNet V1:** *(Slide 33 left)*
    *   Replace every normal convolution with a depthwise separable convolution (depthwise + pointwise).
    *   Stack this block **13 times** → Pool → FC → Softmax.
*   **MobileNet V2 — Bottleneck Block (Inverted Residual):** *(Slides 33–36)*
    *   Called **"inverted"** because traditional bottlenecks (like Inception's) compress first then expand; MobileNet V2 does the opposite — expand first, then compress.
    *   Two key changes over V1:
        1.  **Residual connection** (like ResNet) — input summed directly to output, enabling efficient gradient flow through the network. The skip connection is on the **narrow** (compressed) side.
        2.  **Expansion layer** added before depthwise conv.
    *   **Bottleneck block structure:**
        1.  **Expansion:** 1×1 conv with expansion factor (typically **6×**). E.g., $n \times n \times 3 \rightarrow n \times n \times 18$. This gives the depthwise conv more channels to work with → richer features.
        2.  **Depthwise conv:** 3×3 per-channel (with same padding to maintain dims). $n \times n \times 18 \rightarrow n \times n \times 18$. Uses **ReLU6** ($\min(\max(0,z), 6)$) — a capped ReLU suited for low-precision mobile hardware.
        3.  **Projection (pointwise):** 1×1 conv to project back down. $n \times n \times 18 \rightarrow n \times n \times 3$. Uses a **linear** activation (no ReLU) — hence "linear bottleneck" — to avoid destroying information when compressing to few channels.
    *   Expansion enables **richer computation** inside the block; projection keeps **memory small** between blocks.
    *   Stack this bottleneck block **17 times** → Pool → FC → Softmax.
*   [Sandler et al., 2019. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*]

### Key Takeaways
1.  V1: Replace normal conv with depthwise separable, repeat 13×.
2.  V2: Expansion (6×) → Depthwise → Projection + residual connection, repeat 17×.
3.  Expansion enables richer computation; projection keeps inter-block memory low.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **MobileNet V1** | Depthwise separable conv block ×13 → Pool → FC → Softmax. | كتلة طي فاصل بالعمق ×13 → Pool → FC → Softmax. |
| **MobileNet V2** | Expansion → Depthwise → Projection + skip connection. Block ×17. | توسيع → عمقي → إسقاط + اتصال قافز. الكتلة ×17. |
| **Expansion Factor** | Typically 6×. Increases channels for richer computation. | عادةً 6×. يزيد القنوات لحساب أغنى. |
| **Projection** | 1×1 conv reduces channels back down → low inter-block memory. | طي 1×1 يقلص القنوات مجدداً → ذاكرة منخفضة بين الكتل. |

---

## Lecture 10: EfficientNet

### Detailed Lecture Summary
*   **Problem:** Given a specific device (mobile, edge, GPU), how do you **scale** a neural network to match its computational budget? *(Slide 37–38)*
*   **Three scaling dimensions:**
    1.  **Resolution ($r$):** Input image size.
    2.  **Depth ($d$):** Number of layers.
    3.  **Width ($w$):** Number of channels per layer.
*   **Compound Scaling:** EfficientNet scales **all three simultaneously** using a fixed ratio, rather than just scaling one dimension. *(Slide 38)*
    *   Traditional approach: scale only depth (e.g., ResNet-50 → ResNet-152) or only width — but this hits diminishing returns.
    *   EfficientNet's key insight: there is an optimal **relationship** between $r$, $d$, $w$ for any given compute budget. E.g., if FLOPs double, the best strategy might be to increase depth by 20%, width by 10%, and resolution by 15% — not just doubling one.
    *   E.g., should you double resolution, or increase depth by 50% and width by 20%?
*   **Practical usage:** Use open-source EfficientNet implementations to automatically find good trade-offs between $r$, $d$, $w$ for your target device.
*   [Tan & Le, 2019. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*]

### Key Takeaways
1.  Three ways to scale: resolution, depth, width.
2.  EfficientNet uses **compound scaling** — optimizes all three together.
3.  Use open-source implementations to auto-tune for your device's compute budget.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Resolution Scaling** | Use higher-resolution input images. | استخدام صور مدخلة بدقة أعلى. |
| **Depth Scaling** | Add more layers to the network. | إضافة طبقات أكثر للشبكة. |
| **Width Scaling** | Increase number of channels per layer. | زيادة عدد القنوات لكل طبقة. |
| **Compound Scaling** | Scale $r$, $d$, $w$ simultaneously for optimal accuracy/compute trade-off. | تغيير $r$، $d$، $w$ معاً للتوازن الأمثل بين الدقة والحساب. |

---

## Lecture 11: Practical Advice — Using Open-Source Implementations

### Detailed Lecture Summary
*   *(Transcript only — no dedicated slide; topic later referenced in Slide 47.)*
*   **The problem:** Many published neural networks are **difficult to replicate** from the paper alone. Details like learning rate decay schedules, data preprocessing, and other hyperparameter choices make a significant difference, and papers often omit them. Even AI PhD students at top universities struggle to reproduce results from papers alone.
*   **Solution — Use open-source code:** Many deep learning researchers **open-source their implementations** on GitHub. Before reimplementing a paper from scratch, search for an existing implementation.
    *   **Example workflow (ResNet):** Search "ResNets" on GitHub → find the original authors' repository → check the license (e.g., **MIT license** — one of the most permissive open-source licenses) → `git clone <URL>` → explore the code (e.g., prototext files specifying the 101-layer ResNet configuration in Caffe framework).
    *   If you want a different framework than the one used, search for alternative implementations — popular architectures often have multiple framework ports.
*   **Recommended workflow for CV applications:**
    1.  Pick an architecture you like (from this course, literature, or recommendations).
    2.  Find an open-source implementation on GitHub.
    3.  Download and **build on top of it** — much faster than reimplementing from scratch.
*   **Pre-trained weights:** Some open-source repos include **pre-trained weights** (trained on large datasets with multiple GPUs over long periods). This enables **transfer learning** (next lecture).
*   **Contributing back:** If you implement something yourself, contribute it back to the open-source community.
*   Reimplementing from scratch is a good **learning exercise**, but for production/project work, starting from open source is faster.

### Key Takeaways
1.  Reproducing papers from scratch is hard — hyperparameter details are often missing.
2.  Always search GitHub for open-source implementations before reimplementing.
3.  Check the license (MIT = very permissive). Clone and build on top.
4.  Pre-trained weights from open-source repos enable transfer learning.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Replication Difficulty** | Papers omit hyperparameter details → hard to reproduce. | الأوراق تحذف تفاصيل المعاملات الفائقة → صعب الاستنساخ. |
| **Open-Source Workflow** | Search GitHub → check license → `git clone` → build on top. | ابحث في GitHub → تحقق من الرخصة → `git clone` → ابنِ عليها. |
| **MIT License** | One of the most permissive open-source licenses. | من أكثر رخص المصدر المفتوح تساهلاً. |
| **Pre-trained Weights** | Some repos include weights trained on large data — enables transfer learning. | بعض المستودعات تتضمن أوزاناً مُدربة على بيانات كبيرة — تُمكّن النقل التعلمي. |
| **Contributing Back** | Encouraged to share your own implementations to the community. | يُشجَّع على مشاركة تطبيقاتك مع المجتمع. |

---

## Lecture 12: Practical Advice — Transfer Learning

### Detailed Lecture Summary
*   **Why transfer learning?** Training a CNN from scratch requires weeks of compute on many GPUs. Others have already done this on large public datasets (ImageNet, MS-COCO, Pascal). You can **download their weights** and adapt to your own task — transferring their learned knowledge to your problem. *(Slide 39)*
*   **Motivating example — pet cat classifier:** Suppose you want to classify images as *Tigger*, *Misty*, or *Neither* (3 classes). You have very few training images. Instead of training from scratch:
    1.  Download a network pre-trained on ImageNet (1,000-class output).
    2.  **Remove the original softmax layer** (1,000 classes) and replace it with your own 3-class softmax.
    3.  Freeze the earlier layers and only train the new softmax.
*   **Strategy depends on your data size:**
    *   **Small dataset:** **Freeze** all layers except the final softmax. The frozen layers act as a **fixed feature extractor**. Frameworks support this via `trainable=0` or `freeze=1` flags.
        *   **Speed trick:** Pre-compute the activations of the last frozen layer for every training image and **save them to disk**. Then train only a shallow softmax classifier on these saved features — no need to re-forward-propagate through frozen layers every epoch.
    *   **Medium dataset:** Freeze fewer layers (early layers that detect edges/textures). **Retrain the later layers** (that detect task-specific features) plus your new softmax. You can either keep the downloaded weights as initialization for these later layers, or blow them away and add entirely new hidden units.
    *   **Large dataset:** Use the entire downloaded network as **weight initialization** (replacing random init) and retrain **all** layers with gradient descent — still replace the softmax for your own classes.
    *   General pattern: **more data → freeze fewer layers → train more layers**.
*   **Practical recommendation:** In computer vision, transfer learning is something you should **almost always do**, unless you have an exceptionally large dataset and computational budget to train from scratch.

### Key Takeaways
1.  Transfer learning = download pre-trained weights, replace softmax, fine-tune for your task.
2.  Less data → freeze more layers. More data → retrain more layers.
3.  Pre-compute frozen-layer activations and save to disk to speed up training with small datasets.
4.  In CV, transfer learning should almost always be used — training from scratch is rarely necessary.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Transfer Learning** | Download pre-trained weights, replace softmax, fine-tune on your data. | تنزيل أوزان مُدربة مسبقاً، استبدال softmax، والضبط الدقيق على بياناتك. |
| **Small Dataset** | Freeze all layers, train only softmax. Pre-compute & save frozen activations to disk. | تجميد كل الطبقات، تدريب softmax فقط. حساب مسبق وحفظ التنشيطات المجمدة على القرص. |
| **Medium Dataset** | Freeze early layers, retrain later layers + softmax. | تجميد الطبقات المبكرة، إعادة تدريب الطبقات المتأخرة + softmax. |
| **Large Dataset** | Use pre-trained weights as initialization, retrain all layers. | استخدام الأوزان المُدربة مسبقاً كتهيئة، إعادة تدريب كل الطبقات. |
| **Practical Advice** | Almost always use transfer learning in CV unless you have massive data + compute. | استخدم النقل التعلمي دائماً تقريباً في رؤية الحاسب ما لم تملك بيانات وحوسبة ضخمة. |

---

## Lecture 13: Practical Advice — Data Augmentation

### Detailed Lecture Summary
*   **Why data augmentation?** Computer vision is a complex function (pixels → labels), and almost all CV tasks benefit from more data. Unlike some ML domains where you can get "enough" data, CV practitioners almost always wish they had more. Data augmentation helps whether you use transfer learning or train from scratch. *(Slides 40–43)*
*   **Common spatial augmentation methods:** *(Slide 41)*
    *   **Mirroring (horizontal flip):** Flip the image on the vertical axis. If the flip preserves the label (a horizontally-flipped cat is still a cat), this effectively doubles the training set.
    *   **Random cropping:** Pick random sub-regions of the image. E.g., take several different crops from a cat photo — each gives a slightly different view. Works well as long as crops are a **reasonably large subset** of the original image (tiny crops risk cutting out the object entirely, but in practice this is acceptable).
    *   **Rotation, shearing, local warping:** Also possible, but less commonly used in practice — possibly due to implementation complexity. "No harm trying them," per Andrew.
*   **Color shifting:** *(Slide 42)*
    *   Add/subtract random values $(R, G, B)$ drawn from some probability distribution to each channel. Example: $(+R, -G, +B)$ makes image more purple; $(-R, +G, +B)$ makes it more yellowish. **Motivation:** Real-world illumination varies (sunlight is yellowish, indoor light may be bluish) — the cat's identity doesn't change, but the colors do. Color shifting teaches robustness to these variations.
    *   **PCA Color Augmentation** (from AlexNet paper): Instead of random RGB shifts, compute the **principal components** of the RGB pixel values across the dataset. Then add random multiples of these components. **Effect:** if an image is mostly purple (red + blue tints), PCA augmentation will shift red and blue a lot but relatively little green — it **preserves the overall color tint** rather than making arbitrary shifts. Details in the AlexNet paper; open-source implementations available.
*   **Implementation — pipelining:** *(Slide 43)*
    *   Use one (or more) **CPU threads** to continuously load images from disk and apply distortions (mirroring, cropping, color shifting). These distorted mini-batches are then fed to a separate **GPU thread** for training. CPU augmentation and GPU training run **in parallel**, so augmentation doesn't slow down training.
*   **Hyperparameters:** Data augmentation has its own hyperparameters (how much color shift, crop size, etc.). A good starting point is to use **someone else's open-source implementation** and tune from there if needed.

### Key Takeaways
1.  CV almost always benefits from more data — augmentation is nearly always worthwhile.
2.  Mirroring and random cropping are the most common and easiest augmentations.
3.  Color shifting (especially PCA color augmentation) teaches robustness to lighting changes.
4.  Pipeline CPU-based augmentation with GPU training for efficiency.
5.  Start with open-source augmentation implementations; tune hyperparameters as needed.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Mirroring** | Horizontal flip — doubles effective dataset. Preserves label if object is symmetric. | انعكاس أفقي — يضاعف حجم البيانات الفعلي. يحفظ التسمية إذا كان الكائن متماثلاً. |
| **Random Cropping** | Random sub-regions; works well if crops are reasonably large. | مناطق فرعية عشوائية؛ تعمل جيداً إذا كانت القصاصات كبيرة بما يكفي. |
| **Color Shifting** | Add random $(R, G, B)$ values to channels. Teaches robustness to illumination changes. | إضافة قيم عشوائية $(R, G, B)$ للقنوات. يعلّم المتانة تجاه تغيرات الإضاءة. |
| **PCA Color Augmentation** | Shift RGB along principal components — preserves overall color tint. | إزاحة RGB على طول المركبات الرئيسية — يحفظ اللون العام. |
| **CPU Pipeline** | CPU threads load + distort images in parallel with GPU training. | خيوط المعالج المركزي تحمّل وتشوّه الصور بالتوازي مع تدريب GPU. |
| **Hyperparameters** | Start with open-source defaults, tune from there. | ابدأ بالإعدادات الافتراضية مفتوحة المصدر، ثم اضبطها. |

---

## Lecture 14: Practical Advice — The State of Computer Vision

### Detailed Lecture Summary
*   **The data spectrum:** ML problems range from "lots of data" (e.g., speech recognition) to "relatively little data" (e.g., object detection). Image recognition sits in between — datasets like ImageNet are large (1M+ images), but the problem is so complex that it still feels data-starved. Object detection has even less data because labeling bounding boxes is more expensive than labeling whole images. *(Slides 44–47)*
*   **Data vs. Hand-Engineering:** *(Slide 45)*
    *   Two sources of knowledge for a learning algorithm: **(1) labeled data** (supervised $X, Y$ pairs) and **(2) hand-engineering** (carefully designed features, network architectures, other system components).
    *   **More data → less hand-engineering needed.** You can use simpler architectures and let the network learn. **Less data → more hand-engineering.** Clever architecture design becomes critical — "if you want to be ungenerous, you can say there are more hacks."
    *   Andrew stresses: hand-engineering is **not** a bad thing — it's a very difficult, skillful task that requires insight. It's the best way to get good performance when data is limited.
    *   **CV historically** has relied heavily on hand-engineering (small datasets → complex architectures with many hyperparameters). Even today, despite much larger datasets, there is still heavy architecture engineering — more so than in other ML domains.
    *   Object detection (next week) has even smaller datasets → algorithms become **even more complex** with more specialized components.
    *   **Transfer learning** helps significantly in the low-data regime.
*   **Tips for benchmarks / competitions (not for production):** *(Slide 46)*
    *   **Ensembling:** Train 3–15 networks independently (random initialization), then **average their softmax outputs** (not weights — averaging weights won't work). Gains: typically +1–2% accuracy. Cost: 3–15× inference time. Almost never used in production — too expensive per image.
    *   **Multi-crop at test time:** Apply data augmentation to **test images** too. **10-crop technique:** Take 1 center crop + 4 corner crops from the original image, then do the same on the horizontally mirrored version → 10 crops total. Run all 10 through the classifier and average predictions. Advantage over ensembling: only one network needed (less memory). Disadvantage: still 10× slower inference. Used more in competitions than production.
*   **Practical advice for building systems:** *(Slide 47)*
    *   Start with someone else's **published network architecture** — architectures that work well on one vision task often transfer to others.
    *   Use **open-source implementations** when possible — they've already figured out finicky details (learning rate schedules, hyperparameters).
    *   Use **pre-trained models** and fine-tune — someone else spent weeks training on millions of images; leverage that.
    *   If you have the compute and inclination, training from scratch is fine — especially if inventing new architectures.

### Key Takeaways
1.  CV exists in a "not enough data" regime — hand-engineering (architecture design) is still heavily used.
2.  Two knowledge sources: labeled data and hand-engineering. More data → rely less on hand-engineering.
3.  Ensembling (average outputs of 3–15 networks) and multi-crop (10-crop) boost benchmarks but are too expensive for production.
4.  Always start with published architectures + open-source code + pre-trained models unless you have massive compute.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Data Spectrum** | Speech recognition: lots of data. Image recognition: medium. Object detection: little. | التعرف على الكلام: بيانات كثيرة. التعرف على الصور: متوسطة. كشف الأجسام: قليلة. |
| **Data vs. Hand-Engineering** | More data → simpler design. Less data → more architecture hand-engineering. | بيانات أكثر → تصميم أبسط. بيانات أقل → هندسة معمارية يدوية أكثر. |
| **Ensembling** | Train 3–15 networks, average softmax outputs (not weights). +1–2% accuracy, 3–15× cost. | تدريب 3–15 شبكة، حساب متوسط مخرجات softmax (ليس الأوزان). +1–2% دقة، 3–15× تكلفة. |
| **Multi-crop (10-crop)** | Center + 4 corners + mirror of each = 10 crops. Average predictions. 10× inference cost. | المركز + 4 زوايا + انعكاس لكل = 10 قصاصات. متوسط التنبؤات. 10× تكلفة الاستدلال. |
| **Practical Advice** | Use published architectures + open-source code + pre-trained models + fine-tune. | استخدام بنيات منشورة + أكواد مفتوحة المصدر + نماذج مُدربة مسبقاً + ضبط دقيق. |

---

# Overall Summary

## Course 4, Week 2 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | Why Case Studies | Studying published architectures builds intuition; architectures transfer across tasks. |
| 2 | Classic Networks | **LeNet-5** (60K params, avg pool, sigmoid/tanh), **AlexNet** (60M, ReLU, ImageNet), **VGG-16** (138M, only 3×3 conv + 2×2 pool, channels double). |
| 3 | ResNets | Skip connections: $a^{[l+2]} = g(z^{[l+2]} + a^{[l]})$. Enables 100+ layer training. |
| 4 | Why ResNets Work | Identity function is trivial to learn with skip connections → adding layers can't hurt. |
| 5 | 1×1 Convolutions | Per-pixel FC across channels. Shrinks $n_C$ (bottleneck) or adds non-linearity. |
| 6 | Inception Motivation | Do all filter sizes + pooling in parallel, concatenate. Bottleneck (1×1) reduces cost ~10×. |
| 7 | Inception Network | 4 parallel paths → concat. Side branches regularize. GoogLeNet = stacked inception modules. |
| 8 | MobileNet | Depthwise separable conv (depthwise + pointwise). Cost ratio: $\frac{1}{n_C'} + \frac{1}{f^2}$ (~10× cheaper). |
| 9 | MobileNet Architecture | V1: depthwise separable ×13. V2: expansion→depthwise→projection + residual ×17. |
| 10 | EfficientNet | Compound scaling of resolution, depth, width together for device-specific optimization. |
| 11 | Using Open-Source Implementations | Search GitHub for implementations + pre-trained weights. Faster than reimplementing from papers. |
| 12 | Transfer Learning | Pre-trained weights + fine-tune. Less data → freeze more layers. |
| 13 | Data Augmentation | Mirroring, random cropping, PCA color augmentation. Pipeline CPU augment + GPU train. |
| 14 | State of CV | More data → less hand-engineering. Ensembling + multi-crop for benchmarks. Use open source. |
