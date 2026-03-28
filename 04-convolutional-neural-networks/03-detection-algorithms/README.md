# Deep Learning Specialization — Course 4, Week 3: Detection Algorithms

## Key Terminology Glossary

> Quick-reference definitions for every specialized term introduced or assumed in this week. Terms are grouped by topic and ordered by first appearance.

### Object Localization & Detection

| Term | Definition |
| :--- | :--- |
| **Image Classification** | Given an image, output a single class label (e.g., "car"). No spatial information about where the object is. |
| **Classification with Localization** | Classify an image **and** output a bounding box $(b_x, b_y, b_h, b_w)$ around the single detected object. Assumes one main object per image. |
| **Object Detection** | Detect **multiple** objects of potentially different classes in one image, each with its own bounding box. More general than classification with localization. |
| **Bounding Box** | A rectangle defined by midpoint $(b_x, b_y)$, height $b_h$, and width $b_w$ that encloses a detected object. Coordinates can be absolute pixels or relative to a grid cell. |
| **$p_c$ (Objectness Score)** | A scalar in $\{0, 1\}$ (training) or $[0, 1]$ (prediction) indicating whether **any** object of interest is present. $p_c = 0$ means background — the rest of the output vector becomes "don't care." |
| **Landmark Detection** | Outputting $(l_x, l_y)$ coordinates for key points (landmarks) on an object — e.g., eye corners, mouth shape, body joints. Each landmark must have a consistent identity across images. |

### Sliding Windows & Convolutional Implementation

| Term | Definition |
| :--- | :--- |
| **Sliding Windows Detection** | Exhaustively slide a fixed-size window across the image at multiple scales, running a classifier on each crop. Accurate but computationally expensive with ConvNets. |
| **Convolutional Implementation of Sliding Windows** | Replace FC layers with equivalent convolutional layers (e.g., 5×5 conv with 400 filters replaces a 400-unit FC layer on a 5×5×16 input). This allows the entire image to be processed in **one forward pass**, sharing computation across all window positions. Output is a volume where each spatial position corresponds to one window's prediction. [Sermanet et al., 2014] |
| **Turning FC into Conv** | A fully connected layer on a $k \times k \times c$ input is equivalent to a $k \times k$ convolution with the same number of filters as FC units. Subsequent FC layers become 1×1 convolutions. |

### YOLO Algorithm

| Term | Definition |
| :--- | :--- |
| **YOLO (You Only Look Once)** | A single-shot object detection algorithm. Divides the image into an $S \times S$ grid; each cell predicts bounding boxes and class probabilities. The entire image is processed in one forward pass through a ConvNet, enabling real-time detection. [Redmon et al., 2015] |
| **Grid Cell** | One of the $S \times S$ cells overlaid on the image (e.g., 19×19). An object is assigned to the grid cell containing its **midpoint**. Each cell outputs $p_c, b_x, b_y, b_h, b_w, c_1, \ldots, c_K$. |
| **Bounding Box Encoding (YOLO)** | $b_x, b_y$ are specified **relative to the grid cell** (range $[0,1]$). $b_h, b_w$ are fractions of the grid cell dimensions and **can exceed 1** if the object is larger than the cell. More advanced parametrizations use sigmoid (for $b_x, b_y$) and exponential (for $b_h, b_w$). |

### Evaluation & Post-Processing

| Term | Definition |
| :--- | :--- |
| **Intersection over Union (IoU)** | $\text{IoU} = \frac{\text{Area of Intersection}}{\text{Area of Union}}$ of the predicted and ground-truth bounding boxes. By convention, a detection is "correct" if $\text{IoU} \geq 0.5$. Higher thresholds (0.6, 0.7) are more stringent. Perfect overlap → IoU = 1. |
| **Non-Max Suppression (NMS)** | A post-processing step that eliminates redundant detections. (1) Discard boxes with $p_c \leq$ threshold (e.g., 0.6). (2) Pick the box with the highest $p_c$, output it. (3) Suppress all remaining boxes with IoU $\geq 0.5$ relative to the picked box. (4) Repeat until no boxes remain. Run independently per class. |

### Anchor Boxes

| Term | Definition |
| :--- | :--- |
| **Anchor Box** | A predefined shape (aspect ratio) associated with each grid cell. If $A$ anchor boxes are used, each grid cell predicts $A$ sets of $(p_c, b_x, b_y, b_h, b_w, c_1, \ldots, c_K)$. An object is assigned to the anchor box with the highest IoU with the object's ground-truth bounding box. Enables detecting **multiple objects per grid cell** (e.g., a pedestrian and a car overlapping). |
| **K-Means Anchor Selection** | An advanced method (used in later YOLO versions) that clusters the shapes of training-set bounding boxes using K-means to automatically choose anchor box shapes that are most representative of the dataset. |

### Region Proposals

| Term | Definition |
| :--- | :--- |
| **R-CNN (Regions with CNN features)** | Proposes ~2,000 candidate regions via a segmentation algorithm, then classifies each region with a ConvNet. Outputs class label + refined bounding box. Accurate but slow. [Girshick et al., 2013] |
| **Fast R-CNN** | Improves R-CNN by using a **convolutional implementation** to classify all proposed regions at once instead of one at a time. [Girshick, 2015] |
| **Faster R-CNN** | Replaces the traditional segmentation-based region proposal with a **convolutional neural network** (Region Proposal Network) to propose regions. Faster than Fast R-CNN but still generally slower than YOLO. [Ren et al., 2016] |

### Semantic Segmentation & U-Net

| Term | Definition |
| :--- | :--- |
| **Semantic Segmentation** | Assigning a class label to **every pixel** in the image (e.g., road, car, building). Unlike object detection (bounding boxes), segmentation produces a pixel-level mask. |
| **Segmentation Map** | The output of a semantic segmentation model: an $H \times W \times n_{\text{classes}}$ volume where each pixel has a probability distribution over classes. Taking argmax per pixel yields the final class assignment. |
| **Transpose Convolution (Transposed Conv)** | An operation that **upsamples** a small activation map to a larger one. Takes each input value, multiplies it by the entire filter, and places (with stride) the result onto the output — overlapping regions are summed. Used to increase spatial dimensions in the decoder half of U-Net. |
| **U-Net** | An encoder-decoder architecture shaped like the letter "U." The encoder (left side) uses conv + max pool to compress spatial dimensions. The decoder (right side) uses transpose convolutions to expand back to the original image size. **Skip connections** copy encoder activations directly to corresponding decoder layers, providing fine-grained spatial detail. Final 1×1 conv maps to $n_{\text{classes}}$ channels. [Ronneberger et al., 2015] |
| **Skip Connection (U-Net)** | Copies the activation from an encoder layer and concatenates it with the corresponding decoder layer. Provides high-resolution, low-level features (edges, textures) to complement the low-resolution, high-level semantic information from the decoder path. |

---

## Lecture 1: Object Localization

### Detailed Lecture Summary
*   **Three levels of visual recognition:** *(Slides 1–4)*
    *   **Image Classification:** Input image → single label (e.g., "car"). Already familiar from previous weeks.
    *   **Classification with Localization:** Input image → label **+** bounding box around the single object. One main object per image.
    *   **Object Detection:** Input image → multiple labels + multiple bounding boxes. Multiple objects of different classes.
*   **Extending the ConvNet for Localization:**
    *   Start with a standard ConvNet → softmax over classes (e.g., 1=pedestrian, 2=car, 3=motorcycle, 4=background).
    *   Add **four more output units:** $b_x, b_y, b_h, b_w$ to parameterize the bounding box.
    *   Convention: image upper-left = $(0, 0)$, lower-right = $(1, 1)$. Midpoint $(b_x, b_y)$, height $b_h$, width $b_w$ are fractions of the image dimensions.
*   **Defining the target label $y$:**
    *   $y = [p_c,\; b_x,\; b_y,\; b_h,\; b_w,\; c_1,\; c_2,\; c_3]$ — 8-dimensional vector.
    *   $p_c = 1$ if an object is present → all 8 components matter.
    *   $p_c = 0$ (background) → remaining components are "don't cares."
    *   **Concrete example (car present):**

$$y = \begin{bmatrix} 1 \\ 0.5 \\ 0.7 \\ 0.3 \\ 0.4 \\ 0 \\ 1 \\ 0 \end{bmatrix} \quad \leftarrow \begin{cases} p_c = 1 & \text{(object present)} \\ b_x = 0.5 & \text{(midpoint ~50% right)} \\ b_y = 0.7 & \text{(midpoint ~70% down)} \\ b_h = 0.3 & \text{(30% of image height)} \\ b_w = 0.4 & \text{(40% of image width)} \\ c_1 = 0 & \text{(not pedestrian)} \\ c_2 = 1 & \text{(is car)} \\ c_3 = 0 & \text{(not motorcycle)} \end{cases}$$

    *   **When no object (background):**

$$y = \begin{bmatrix} 0 \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \end{bmatrix} \quad \leftarrow \text{don't cares}$$

*   **Loss function:**
    *   Using squared error (simplified version):

$$\mathcal{L}(\hat{y}, y) = \begin{cases} \displaystyle\sum_{i=1}^{8} (\hat{y}_i - y_i)^2 & \text{if } y_1 = 1 \;(p_c = 1) \\[8pt] (\hat{y}_1 - y_1)^2 & \text{if } y_1 = 0 \;(p_c = 0) \end{cases}$$

    *   When $p_c = 1$: penalize squared error on **all 8 components** — bounding box, class, and objectness.
    *   When $p_c = 0$: penalize only the $p_c$ prediction — the remaining 7 components are don't cares.
    *   **In practice**, you can use component-specific losses:
        *   $p_c$: **logistic regression loss** (binary cross-entropy).
        *   $b_x, b_y, b_h, b_w$: **squared error**.
        *   $c_1, c_2, c_3$: **softmax loss** (cross-entropy over classes).
*   **Key insight:** Having a neural network output real numbers to specify **where** things are in the picture is a very powerful idea that extends beyond just bounding boxes.

### Key Takeaways
1.  Classification with localization adds 4 bounding box outputs ($b_x, b_y, b_h, b_w$) + objectness $p_c$ to a standard classifier.
2.  Target label $y$ is 8D: $[p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$.
3.  Loss function: if $p_c = 1$, $\mathcal{L} = \sum_{i=1}^{8}(\hat{y}_i - y_i)^2$; if $p_c = 0$, $\mathcal{L} = (\hat{y}_1 - y_1)^2$ (only $p_c$ matters).
4.  In practice: logistic loss for $p_c$, squared error for bbox, softmax loss for classes.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Image Classification** | Single label, no spatial info. | تسمية واحدة، بدون معلومات مكانية. |
| **Classification with Localization** | Label + bounding box for one object. | تسمية + مربع إحاطة لكائن واحد. |
| **Object Detection** | Multiple labels + bounding boxes for multiple objects. | تسميات متعددة + مربعات إحاطة لعدة كائنات. |
| **Target Label $y$** | $[p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$. $p_c=0$ → don't cares. | $[p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$. $p_c=0$ → لا يهم. |
| **Loss ($p_c=1$)** | $\mathcal{L} = \sum_{i=1}^{8}(\hat{y}_i - y_i)^2$ — penalize all 8 components. | $\mathcal{L} = \sum_{i=1}^{8}(\hat{y}_i - y_i)^2$ — معاقبة كل المكونات الثمانية. |
| **Loss ($p_c=0$)** | $\mathcal{L} = (\hat{y}_1 - y_1)^2$ — penalize only $p_c$. | $\mathcal{L} = (\hat{y}_1 - y_1)^2$ — معاقبة $p_c$ فقط. |
| **Bounding Box Convention** | Upper-left $(0,0)$, lower-right $(1,1)$. Midpoint + height + width. | أعلى اليسار $(0,0)$، أسفل اليمين $(1,1)$. نقطة الوسط + الارتفاع + العرض. |

---

## Lecture 2: Landmark Detection

### Detailed Lecture Summary
*   **Generalizing localization:** Instead of outputting only a bounding box, the neural network can output $(x, y)$ coordinates for **any number of landmarks** — key points on the object. *(Slides 5–6)*
*   **Face recognition example:**
    *   Detect corner of one eye → output $(l_x, l_y)$.
    *   Detect all four corners of both eyes → output $(l_{1x}, l_{1y}), (l_{2x}, l_{2y}), (l_{3x}, l_{3y}), (l_{4x}, l_{4y})$.
    *   Full face: define **64 landmarks** — eye corners, mouth shape, nose edges, jawline.
    *   Output: $1 + 2 \times 64 = $ **129 output units** (1 for face/no-face + 128 coordinates).
    *   Output vector: $[\text{face?},\; l_{1x}, l_{1y},\; l_{2x}, l_{2y},\; \ldots,\; l_{64x}, l_{64y}]$.
*   **Applications:**
    *   **Emotion recognition** from faces (smiling, frowning).
    *   **AR/Snapchat filters** — place crowns, hats, effects by knowing exact face landmark positions.
    *   **Pose estimation** — define key body positions (chest midpoint, shoulders, elbows, wrists) → output $(l_{1x}, l_{1y}), \ldots, (l_{32x}, l_{32y})$.
*   **Requirements:**
    *   Labeled training set where **humans annotated** all landmark coordinates.
    *   **Consistent identity:** landmark 1 must always be the same point (e.g., left eye outer corner) across all images.

### Key Takeaways
1.  Landmark detection = output $(x, y)$ pairs for key points. Just add more output units.
2.  Applications: face recognition, AR filters, pose estimation.
3.  Landmark identity must be consistent across all training images.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Landmark Detection** | Output $(l_x, l_y)$ for each key point. 64 landmarks → 129 outputs. | إخراج $(l_x, l_y)$ لكل نقطة رئيسية. 64 معلم → 129 مخرج. |
| **Face Landmarks** | Eye corners, mouth, nose, jawline → emotion recognition + AR filters. | زوايا العين، الفم، الأنف، خط الفك → التعرف على المشاعر + فلاتر AR. |
| **Pose Estimation** | Key body positions (chest, shoulders, elbows, wrists) as landmarks. | مواقع الجسم الرئيسية (الصدر، الكتفين، المرفقين، المعصمين) كمعالم. |
| **Consistency Requirement** | Each landmark ID must always refer to the same anatomical point. | كل معرف معلم يجب أن يشير دائماً لنفس النقطة التشريحية. |

---

## Lecture 3: Object Detection

### Detailed Lecture Summary
*   **Training a car detector:** *(Slide 8)*
    *   Create a labeled training set of **closely cropped** images — car centered in frame → label 1, no car → label 0.
    *   Train a ConvNet on these crops to output 0 or 1.
*   **Sliding Windows Detection:** *(Slide 9)*
    *   At test time, pick a window size. Slide the window across the entire image with some stride. At each position, crop out the region, run it through the ConvNet → 0/1.
    *   Repeat with **larger window sizes** (multiple scales) to detect objects at different sizes.
    *   The hope: at least one window position/scale will tightly enclose the car.
*   **Huge disadvantage — computational cost:**
    *   Many cropped regions, each run independently through the ConvNet.
    *   Coarse stride → misses precise positions. Fine stride → enormous computation.
    *   Before neural networks, simpler classifiers (linear over hand-engineered features) made sliding windows feasible. With ConvNets, it's infeasibly slow.
*   **Solution preview:** Convolutional implementation of sliding windows (next lecture).

### Key Takeaways
1.  Sliding windows: slide a classifier at multiple positions and scales across the image.
2.  Computationally expensive with ConvNets — each crop processed independently.
3.  Coarse stride hurts accuracy; fine stride is too expensive.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Closely Cropped Training** | Train ConvNet on car-centered crops → 0/1. | تدريب ConvNet على قصاصات متمركزة على السيارة → 0/1. |
| **Sliding Windows** | Slide fixed-size window across image at multiple scales. | تمرير نافذة ثابتة الحجم عبر الصورة بأحجام متعددة. |
| **Computational Cost** | Each crop run independently → very slow with ConvNets. | كل قصاصة تُعالج مستقلة → بطيء جداً مع ConvNets. |
| **Stride Trade-off** | Coarse stride = fast but inaccurate. Fine stride = accurate but slow. | خطوة واسعة = سريع لكن غير دقيق. خطوة ضيقة = دقيق لكن بطيء. |

---

## Lecture 4: Convolutional Implementation of Sliding Windows

### Detailed Lecture Summary
*   **Turning FC layers into convolutional layers:** *(Slide 11)*
    *   Example: 14×14×3 → 5×5 conv (16 filters) → 10×10×16 → 2×2 max pool → 5×5×16 → **FC 400** → **FC 400** → softmax (4 classes).
    *   The FC layer on 5×5×16 input = 5×5 conv with 400 filters → 1×1×400. Next FC = 1×1 conv with 400 filters → 1×1×400. Softmax = 1×1 conv with 4 filters → 1×1×4.
    *   Mathematically identical — each of the 400 filter outputs is an arbitrary linear function of the 5×5×16 activations.
*   **Convolutional sliding windows:** *(Slides 12–13)*
    *   Instead of running the ConvNet on each crop independently, run it **once on the entire image**.
    *   **Example 1:** 16×16×3 test image (stride 2 sliding window on 14×14 crops → 4 positions).
        *   Run the full ConvNet → final output: **2×2×4**. Each 1×1×4 slice corresponds to one window position's classification.
        *   Shares computation in overlapping regions — much faster than 4 independent forward passes.
    *   **Example 2:** 28×28×3 test image → output: **8×8×4**. Each position = one sliding window result. Max pool stride of 2 means the sliding window effectively has stride 2 on the original image.
*   **Key advantage:** One forward pass replaces hundreds/thousands of independent classifier runs.
*   **Remaining weakness:** Bounding box positions are constrained to the grid — not precise enough.
*   [Sermanet et al., 2014. *OverFeat: Integrated recognition, localization and detection using convolutional networks*]

### Key Takeaways
1.  FC layers can be replaced by equivalent convolutional layers (5×5 conv for first FC, 1×1 conv for subsequent FCs).
2.  One forward pass on the whole image gives predictions for all window positions simultaneously.
3.  Massive computational savings, but bounding boxes are still limited to discrete grid positions.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **FC → Conv** | FC on $k \times k \times c$ = $k \times k$ conv with same number of filters. | FC على $k \times k \times c$ = طي $k \times k$ بنفس عدد المرشحات. |
| **Single Forward Pass** | Run ConvNet once on entire image → output volume encodes all window predictions. | تشغيل ConvNet مرة واحدة على الصورة بالكامل → حجم الناتج يرمّز كل تنبؤات النوافذ. |
| **Output Shape** | 16×16 input → 2×2×4 output (4 window positions). 28×28 → 8×8×4 (64 positions). | مدخل 16×16 → ناتج 2×2×4 (4 مواقع). 28×28 → 8×8×4 (64 موقع). |
| **Limitation** | Bounding boxes snapped to grid — not precise. | مربعات الإحاطة مقيدة بالشبكة — غير دقيقة. |

---

## Lecture 5: Bounding Box Predictions (YOLO)

### Detailed Lecture Summary
*   **Problem with convolutional sliding windows:** Bounding boxes snap to discrete grid positions — can't output precise or non-square bounding boxes. *(Slides 14–17)*
*   **YOLO algorithm (You Only Look Once):** *(Slides 16–17)*
    *   Place an $S \times S$ grid on the image (e.g., $3 \times 3$ for illustration; $19 \times 19$ in practice).
    *   For each grid cell, output $y = [p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$ — same vector from Lecture 1.
    *   **Object assignment:** Each object is assigned to the grid cell containing its **midpoint**. Even if the object spans multiple cells, it belongs to exactly one cell.
    *   **Total output volume:** $S \times S \times 8$ (e.g., $3 \times 3 \times 8$). In practice with 19×19 and 5 anchor boxes: $19 \times 19 \times 40$.
*   **Training:** Input image (e.g., 100×100×3) → ConvNet → output $S \times S \times 8$. Train with backpropagation.
*   **Test time:** Forward pass → read off $p_c$, bounding box, and class for each cell.
*   **Bounding box encoding:** *(Slide 17)*
    *   Coordinates are **relative to the grid cell**: upper-left of cell = $(0,0)$, lower-right = $(1,1)$.
    *   $b_x, b_y \in [0, 1]$ (midpoint must be inside the cell by construction).
    *   $b_h, b_w$ can be $> 1$ (object larger than the cell).
    *   **Concrete example** (car in the right grid cell):

$$y = \begin{bmatrix} 1 \\ 0.4 \\ 0.3 \\ 0.5 \\ 0.9 \\ 0 \\ 1 \\ 0 \end{bmatrix} \quad \leftarrow \begin{cases} p_c = 1 \\ b_x = 0.4 & \text{(~40% right within cell)} \\ b_y = 0.3 & \text{(~30% down within cell)} \\ b_h = 0.5 & \text{(50% of cell height)} \\ b_w = 0.9 & \text{(90% of cell width)} \\ c_2 = 1 & \text{(car)} \end{cases}$$

    *   Advanced parametrizations: $\sigma(\cdot)$ (sigmoid) for $b_x, b_y$ to ensure $\in [0, 1]$; $e^{(\cdot)}$ (exponential) for $b_h, b_w$ to ensure $\geq 0$.
*   **Advantages:**
    1.  Outputs **precise** bounding boxes of any aspect ratio (not snapped to a grid).
    2.  **Single convolutional implementation** — one forward pass, very fast, real-time capable.
*   [Redmon et al., 2015. *You Only Look Once: Unified real-time object detection*]

### Key Takeaways
1.  YOLO divides image into $S \times S$ grid; each cell predicts object presence + bounding box + class.
2.  Bounding box coordinates are relative to the grid cell: $b_x, b_y \in [0,1]$; $b_h, b_w$ can exceed 1.
3.  One forward pass through the ConvNet → all predictions simultaneously → real-time speed.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **YOLO Grid** | $S \times S$ grid (e.g., 19×19). Each cell predicts $[p_c, b_x, b_y, b_h, b_w, c_1, \ldots]$. | شبكة $S \times S$ (مثلاً 19×19). كل خلية تتنبأ بـ $[p_c, b_x, b_y, b_h, b_w, c_1, \ldots]$. |
| **Object Assignment** | Assigned to the cell containing the object's midpoint. | يُسند للخلية التي تحتوي نقطة منتصف الكائن. |
| **Relative Coordinates** | $b_x, b_y \in [0,1]$; $b_h, b_w$ can be $>1$. | $b_x, b_y \in [0,1]$؛ $b_h, b_w$ يمكن أن تكون $>1$. |
| **Single Forward Pass** | One ConvNet pass → all $S \times S$ predictions. Real-time capable. | تمريرة أمامية واحدة → كل تنبؤات $S \times S$. قادر على الوقت الحقيقي. |

---

## Lecture 6: Intersection Over Union (IoU)

### Detailed Lecture Summary
*   **Purpose:** Evaluate how accurate a predicted bounding box is relative to the ground truth. *(Slides 18–19)*
*   **Definition:**

$$\text{IoU} = \frac{\text{Area of Intersection}}{\text{Area of Union}}$$

*   If predicted and ground truth boxes overlap perfectly → IoU = 1.
*   **Convention:** Detection is judged "correct" if IoU $\geq 0.5$. This is a human-chosen threshold with no deep theoretical basis.
*   More stringent thresholds (0.6, 0.7) are sometimes used. Threshold rarely drops below 0.5.
*   **Dual use:**
    1.  **Evaluation metric** — measure detection accuracy.
    2.  **Component in non-max suppression** — measure overlap between predicted boxes (next lecture).

### Key Takeaways
1.  IoU = intersection area / union area of two bounding boxes.
2.  Standard threshold: IoU $\geq 0.5$ = correct detection. Higher = more stringent.
3.  IoU is also used inside non-max suppression to measure box overlap.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **IoU Formula** | $\frac{\text{Intersection Area}}{\text{Union Area}}$. Perfect overlap → 1. | $\frac{\text{مساحة التقاطع}}{\text{مساحة الاتحاد}}$. تطابق تام → 1. |
| **Standard Threshold** | IoU $\geq 0.5$ → "correct." Sometimes 0.6 or 0.7. | IoU $\geq 0.5$ → "صحيح." أحياناً 0.6 أو 0.7. |
| **Dual Use** | (1) Evaluate detection accuracy. (2) Measure overlap in NMS. | (1) تقييم دقة الكشف. (2) قياس التداخل في NMS. |

---

## Lecture 7: Non-Max Suppression

### Detailed Lecture Summary
*   **Problem:** Multiple grid cells may detect the **same object**, each outputting its own bounding box with a high $p_c$ — you get duplicate detections. *(Slides 20–24)*
*   **Non-max suppression algorithm:** *(Slide 24)*
    *   Each output prediction per grid cell is: $[p_c,\; b_x,\; b_y,\; b_h,\; b_w]$ (simplified single-class). For multi-class, the effective confidence for class $k$ is $p_c \times c_k$.
    *   **Algorithm steps:**
    1.  **Discard** all boxes with $p_c \leq 0.6$ (low-confidence predictions).
    2.  **While** remaining boxes exist:
        *   Pick the box with the **highest** $p_c$ → output it as a final prediction.
        *   **Suppress** (discard) all remaining boxes with IoU $\geq 0.5$ relative to the just-output box.
    3.  Repeat until all boxes are either output or suppressed.
*   **Multi-class:** Run non-max suppression **independently for each class** (pedestrians, cars, motorcycles separately).
*   **Intuition behind the name:** "Non-max" = suppress all detections that are not the maximum — keep only the most confident detection per object.

### Key Takeaways
1.  NMS eliminates duplicate detections of the same object.
2.  Algorithm: discard low-$p_c$ → greedily pick highest $p_c$ → suppress high-IoU neighbors → repeat.
3.  Run NMS independently per class when detecting multiple object types.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Duplicate Problem** | Multiple grid cells detect same object → multiple bounding boxes. | عدة خلايا تكشف نفس الكائن → مربعات إحاطة متعددة. |
| **NMS Step 1** | Discard boxes with $p_c \leq 0.6$. | حذف المربعات مع $p_c \leq 0.6$. |
| **NMS Step 2** | Pick highest $p_c$ → output → suppress boxes with IoU $\geq 0.5$. | اختيار أعلى $p_c$ → إخراج → قمع المربعات مع IoU $\geq 0.5$. |
| **Per-Class NMS** | Run NMS independently for each object class. | تشغيل NMS بشكل مستقل لكل فئة كائن. |

---

## Lecture 8: Anchor Boxes

### Detailed Lecture Summary
*   **Problem:** Each grid cell can detect only **one** object. What if a pedestrian and a car have midpoints in the same cell? *(Slides 25–28)*
*   **Solution — Anchor boxes:**
    *   Predefine $A$ anchor box shapes (e.g., 2: one tall/skinny, one wide/flat).
    *   Expand the output vector: repeat $[p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$ for each anchor → output per cell becomes $A \times 8$-dimensional:

$$y = \begin{bmatrix} \underbrace{p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3}_{\text{Anchor box 1}} \\ \underbrace{p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3}_{\text{Anchor box 2}} \end{bmatrix}$$

    *   Output volume: $S \times S \times A \times (5 + K)$ where $K$ = number of classes.
*   **Object-to-anchor assignment:** Assign each object to the anchor box with the **highest IoU** between the anchor shape and the object's ground-truth bounding box.
    *   Tall/skinny objects (pedestrians) → anchor box 1. Wide objects (cars) → anchor box 2.
*   **Example with 2 anchors:** *(Slide 28)*
    *   Grid cell with pedestrian + car:

$$y = \begin{bmatrix} 1 \\ b_x \\ b_y \\ b_h \\ b_w \\ 1 \\ 0 \\ 0 \\ \hline 1 \\ b_x \\ b_y \\ b_h \\ b_w \\ 0 \\ 1 \\ 0 \end{bmatrix} \leftarrow \begin{array}{l} \text{Anchor 1: pedestrian} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \text{Anchor 2: car} \end{array}$$

    *   Grid cell with only a car:

$$y = \begin{bmatrix} 0 \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ \hline 1 \\ b_x \\ b_y \\ b_h \\ b_w \\ 0 \\ 1 \\ 0 \end{bmatrix} \leftarrow \begin{array}{l} \text{Anchor 1: no object} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \text{Anchor 2: car} \end{array}$$
*   **Edge cases** (handled by default tiebreakers):
    *   More objects than anchors in one cell.
    *   Two objects both best-matching the same anchor.
    *   In practice with 19×19 grids, these are rare.
*   **Better motivation:** Anchor boxes allow the network to **specialize** — some output units learn to detect tall/skinny objects, others learn wide/flat objects.
*   **Choosing anchors:** Hand-pick 5–10 diverse shapes, or use **K-means** on training-set bounding box shapes for automatic selection (later YOLO versions).

### Key Takeaways
1.  Anchor boxes let a single grid cell detect multiple objects by associating each detection with a different anchor shape.
2.  Object assigned to the anchor with the highest IoU with its ground-truth box.
3.  Specialization benefit: different anchors learn different object aspect ratios.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Anchor Boxes** | Predefined shapes. Each cell outputs one prediction per anchor. | أشكال محددة مسبقاً. كل خلية تخرج تنبؤاً واحداً لكل مرساة. |
| **Assignment Rule** | Object → anchor with highest IoU to ground-truth box. | الكائن → المرساة ذات أعلى IoU مع المربع الحقيقي. |
| **Output Volume** | $S \times S \times A \times (5+K)$. E.g., $3 \times 3 \times 2 \times 8 = 3 \times 3 \times 16$. | $S \times S \times A \times (5+K)$. مثلاً $3 \times 3 \times 2 \times 8 = 3 \times 3 \times 16$. |
| **Specialization** | Tall anchor → pedestrians. Wide anchor → cars. | مرساة طويلة → مشاة. مرساة عريضة → سيارات. |
| **K-Means Selection** | Cluster training bounding box shapes to auto-choose anchors. | تجميع أشكال مربعات التدريب لاختيار المراسي تلقائياً. |

---

## Lecture 9: Putting It Together — YOLO Algorithm

### Detailed Lecture Summary
*   **Training:** *(Slide 30)*
    *   For 3 classes (pedestrian, car, motorcycle) with 2 anchor boxes on a 3×3 grid:
        *   Output: $3 \times 3 \times 2 \times 8 = 3 \times 3 \times 16$.
        *   $(5 + K) = 5 + 3 = 8$ per anchor. $A = 2$ anchors.
    *   For each grid cell, construct the 16D target vector $y$:
        *   No object → $p_c = 0$ for both anchors, rest are don't cares:

$$y = \begin{bmatrix} 0 \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ 0 \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \end{bmatrix}$$

        *   Object present (e.g., car matching anchor box 2) → assign to best anchor; set $p_c = 1$, encode bounding box and class:

$$y = \begin{bmatrix} 0 \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ ? \\ 1 \\ b_x \\ b_y \\ b_h \\ b_w \\ 0 \\ 1 \\ 0 \end{bmatrix} \quad \leftarrow \begin{array}{l} \text{Anchor 1: no object} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \phantom{.} \\ \text{Anchor 2: car detected} \end{array}$$
    *   In practice: 19×19 grid, 5 anchors → output $19 \times 19 \times 40$.
*   **Making predictions:** *(Slide 31)*
    *   Input image → ConvNet → $S \times S \times A \times (5+K)$ output.
    *   Read off $p_c$, bounding box, and class for each cell/anchor pair.
    *   Neural network outputs numbers for all positions — cells with no object will have $p_c \approx 0$ (rest is noise).
*   **Non-max suppression output:** *(Slide 32)*
    1.  For each grid cell, get $A$ predicted bounding boxes.
    2.  Discard low-probability predictions ($p_c$ below threshold).
    3.  For **each class independently**, run non-max suppression to generate final predictions.
*   **End result:** Detected objects with class labels and precise bounding boxes — real-time capable.

### Key Takeaways
1.  Training: construct $S \times S \times A \times (5+K)$ target volume from labeled data.
2.  Prediction: one forward pass → read off detections → NMS per class.
3.  The full YOLO pipeline: grid assignment → ConvNet → NMS → final detections.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Training Output** | $S \times S \times A \times (5+K)$. E.g., $19 \times 19 \times 5 \times 8 = 19 \times 19 \times 40$. | $S \times S \times A \times (5+K)$. مثلاً $19 \times 19 \times 5 \times 8 = 19 \times 19 \times 40$. |
| **Label Construction** | Assign object to grid cell (midpoint) + best anchor (IoU). Set $p_c$, bbox, class. | إسناد الكائن لخلية الشبكة (نقطة الوسط) + أفضل مرساة (IoU). تعيين $p_c$، المربع، الفئة. |
| **Prediction Pipeline** | Forward pass → read predictions → discard low $p_c$ → NMS per class. | تمريرة أمامية → قراءة التنبؤات → حذف $p_c$ المنخفض → NMS لكل فئة. |

---

## Lecture 10: Region Proposals (Optional)

### Detailed Lecture Summary
*   **Motivation:** Sliding windows classifies many regions where there's clearly no object. Region proposal methods try to select only the **promising** regions to classify. *(Slides 33–35)*
*   **R-CNN (Regions with CNN features):** *(Slide 34)*
    *   Run a **segmentation algorithm** to find ~2,000 "blobs" (candidate regions).
    *   Place bounding boxes around each blob.
    *   Run a ConvNet classifier on each proposed region → output class label + refined bounding box.
    *   Much fewer regions than exhaustive sliding windows, but still slow (one-at-a-time classification).
    *   [Girshick et al., 2013]
*   **Fast R-CNN:** *(Slide 35)*
    *   Uses **convolutional implementation** to classify all proposed regions at once (similar to convolutional sliding windows).
    *   Faster than R-CNN, but the region proposal step itself (segmentation) is still slow.
    *   [Girshick, 2015]
*   **Faster R-CNN:** *(Slide 35)*
    *   Replaces the segmentation-based proposal with a **convolutional neural network** (Region Proposal Network) to propose regions.
    *   Much faster than Fast R-CNN, but still generally slower than YOLO.
    *   [Ren et al., 2016]
*   **Andrew's personal opinion:** Single-shot approaches like YOLO (everything in one pass, no separate proposal step) seem more promising long-term than two-stage approaches (propose then classify).

### Key Takeaways
1.  R-CNN: segmentation → ~2,000 proposals → classify each → slow.
2.  Fast R-CNN: convolutional classification of proposals → faster, but proposal step still slow.
3.  Faster R-CNN: CNN-based proposals → faster still, but typically slower than YOLO.
4.  Single-shot methods (YOLO) avoid the two-step pipeline entirely.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **R-CNN** | Segmentation → ~2,000 regions → classify one at a time. Slow. | تقسيم → ~2,000 منطقة → تصنيف واحدة تلو الأخرى. بطيء. |
| **Fast R-CNN** | Convolutional classification of all proposals at once. | تصنيف تلافيفي لكل المقترحات دفعة واحدة. |
| **Faster R-CNN** | CNN proposes regions (Region Proposal Network). Faster but still < YOLO. | CNN يقترح المناطق (شبكة اقتراح المناطق). أسرع لكن لا يزال < YOLO. |
| **Single-Shot vs. Two-Stage** | YOLO (one pass) vs. R-CNN family (propose then classify). Andrew prefers single-shot. | YOLO (تمريرة واحدة) مقابل عائلة R-CNN (اقتراح ثم تصنيف). أندرو يفضل التمريرة الواحدة. |

---

## Lecture 11: Semantic Segmentation with U-Net

### Detailed Lecture Summary
*   **Beyond object detection:** Semantic segmentation labels **every pixel** — not just bounding boxes. *(Slides 36–40)*
*   **Object detection vs. semantic segmentation:** *(Slide 37)*
    *   Detection: bounding boxes around objects.
    *   Segmentation: pixel-level masks. E.g., for self-driving: which pixels are drivable road? Which are other vehicles?
*   **Applications:** *(Slide 38)*
    *   **Self-driving cars:** Identify drivable surface at the pixel level.
    *   **Medical imaging:** Segment lungs, heart, clavicle from chest X-rays. Segment brain tumors from MRI scans — saves radiologists time and aids surgical planning.
*   **Per-pixel class labels:** *(Slides 39–40)*
    *   Binary: 1 = car, 0 = not car.
    *   Multi-class: 1 = car, 2 = building, 3 = road. Each pixel gets one class.
*   **From classification to segmentation architecture:** *(Slides 41–42)*
    *   Standard ConvNet: input image → shrinking spatial dims → class label.
    *   Segmentation: after the encoder (shrinking), add a **decoder** that expands spatial dims back to the original image size.
    *   The expansion uses **transpose convolutions** (next lecture).
    *   Output: $H \times W \times n_{\text{classes}}$.

### Key Takeaways
1.  Semantic segmentation = per-pixel classification. Every pixel gets a class label.
2.  Key change from classification: add a decoder that expands back to original image dimensions.
3.  Applications: self-driving (drivable surface), medical imaging (organ/tumor segmentation).

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Semantic Segmentation** | Label every pixel with a class. Output: $H \times W \times n_{\text{classes}}$. | تسمية كل بكسل بفئة. الناتج: $H \times W \times n_{\text{classes}}$. |
| **Detection vs. Segmentation** | Bounding boxes vs. pixel-level masks. | مربعات إحاطة مقابل أقنعة على مستوى البكسل. |
| **Encoder-Decoder** | Encoder compresses (conv + pool). Decoder expands (transpose conv). | المرمّز يضغط (conv + pool). المفكّك يوسّع (transpose conv). |
| **Applications** | Self-driving (road pixels), medical imaging (organ/tumor segmentation). | القيادة الذاتية (بكسلات الطريق)، التصوير الطبي (تقسيم الأعضاء/الأورام). |

---

## Lecture 12: Transpose Convolutions

### Detailed Lecture Summary
*   **Goal:** Take a small activation map (e.g., 2×2) and expand it to a larger one (e.g., 4×4). *(Slide 43)*
*   **Normal convolution recap:** 6×6×3 input, 3×3×3 filters, 5 filters → 4×4×5 output (shrinks).
*   **Transpose convolution:** 2×2 input, 3×3 filter ($f \times f = 3 \times 3$), stride $s=2$, padding $p=1$ → 4×4 output (grows).
*   **Key difference from normal conv:** In normal convolution, the filter is placed on the **input**. In transpose convolution, each input value is multiplied by the filter and placed on the **output**.
*   **How it works step by step:**
    1.  Take each input value (e.g., value = 2 at position $(0,0)$).
    2.  Multiply it by **every element** of the 3×3 filter → get a 3×3 weighted patch.
    3.  Place this patch on the output grid at the position dictated by the stride. Ignore padded regions.
    4.  Move to the next input value (stride determines shift in output space).
    5.  Where patches **overlap**, **add** the values together.
    6.  After processing all input values, the summed output grid is the final result.
*   **Parameters:** Filter $f \times f$, stride $s$, padding $p$ — same hyperparameters as normal convolution, but the effect is reversed (upsampling instead of downsampling).
*   **Why this specific method?** Multiple ways exist to upsample, but transpose convolution has **learnable parameters** in the filter — the network learns the best upsampling strategy via backpropagation.

### Key Takeaways
1.  Transpose convolution: multiply each input value by the entire filter, place on output with stride, sum overlaps.
2.  2×2 input with 3×3 filter, stride 2, padding 1 → 4×4 output.
3.  Learnable upsampling — the filter parameters are trained via backpropagation.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Transpose Conv** | Each input value × filter → place on output grid → sum overlaps. | كل قيمة مدخلة × المرشح → توضع على شبكة الناتج → جمع المتداخل. |
| **Effect** | Upsamples: small input → larger output. | رفع الدقة: مدخل صغير → ناتج أكبر. |
| **Parameters** | Filter $f \times f$, stride $s$, padding $p$ — same as conv but reversed spatial effect. | مرشح $f \times f$، خطوة $s$، حشو $p$ — نفس conv لكن بتأثير مكاني معكوس. |
| **Learnable** | Filter values are trained via backpropagation. | قيم المرشح تُدرَّب عبر الانتشار العكسي. |

---

## Lecture 13: U-Net Architecture Intuition

### Detailed Lecture Summary
*   **High-level architecture:** *(Slide 44)*
    *   **First half (encoder):** Normal convolutions + max pooling → spatial dimensions shrink, channels grow. The compressed representation captures **high-level semantic information** (e.g., "there's a cat in the lower right") but loses fine spatial detail.
    *   **Second half (decoder):** Transpose convolutions → spatial dimensions grow back to original size.
*   **Skip connections — the key modification:** *(Slide 45)*
    *   Copy activations from encoder layers directly to the corresponding decoder layers.
    *   **Why?** The decoder needs two types of information:
        1.  **High-level contextual** information from the previous decoder layer (low resolution but semantically rich — "cat-like stuff in this region").
        2.  **Fine-grained spatial** information from the corresponding encoder layer (high resolution but low-level — "furry texture at this exact pixel position").
    *   The skip connection provides the fine-grained detail that was lost during downsampling.
    *   Result: the decoder can make precise pixel-level decisions by combining "what" (from deep layers) with "where" (from early layers).

### Key Takeaways
1.  U-Net = encoder (compress) + decoder (expand) with skip connections.
2.  Skip connections provide fine-grained spatial detail lost during downsampling.
3.  Decoder combines high-level semantics (deep layers) + low-level detail (early layers) for precise segmentation.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Encoder** | Conv + pool → shrink spatial dims, grow channels. Captures semantics. | Conv + pool → تقليص الأبعاد المكانية، زيادة القنوات. يلتقط الدلالات. |
| **Decoder** | Transpose conv → expand back to original size. | Transpose conv → التوسع للحجم الأصلي. |
| **Skip Connections** | Copy encoder activations to decoder → provide fine-grained spatial info. | نسخ تنشيطات المرمّز للمفكّك → توفير معلومات مكانية دقيقة. |
| **Two Information Types** | High-level context (deep) + low-level detail (early) → precise segmentation. | سياق عالي المستوى (عميق) + تفاصيل منخفضة المستوى (مبكرة) → تقسيم دقيق. |

---

## Lecture 14: U-Net Architecture

### Detailed Lecture Summary
*   **Full architecture detail:** *(Slides 45–46)*
    *   Input: $H \times W \times 3$.
    *   [Ronneberger et al., 2015. *U-Net: Convolutional Networks for Biomedical Image Segmentation*] — originally for biomedical images but broadly applicable.
    *   **Encoder (left side of the "U"):**
        *   Repeated blocks of: **Conv + ReLU** → **Conv + ReLU** → **Max Pool** (halves $H, W$; increases channels).
        *   Multiple such blocks progressively reduce spatial dimensions.
    *   **Bottom of the "U":** Smallest spatial resolution, deepest channels.
    *   **Decoder (right side of the "U"):**
        *   **Transpose Conv** (green arrow) → increases spatial dimensions.
        *   **Skip connection** (gray arrow) → copy + concatenate encoder activations from the corresponding level. The concatenated volume has: transposed conv channels (light blue) + encoder channels (dark blue).
        *   **Conv + ReLU** → **Conv + ReLU** to process the concatenated features.
        *   Repeat upward until spatial dims match the original input.
    *   **Final layer:** **1×1 convolution** (magenta arrow) → output $H \times W \times n_{\text{classes}}$.
    *   Per pixel: argmax over $n_{\text{classes}}$ channels → class assignment → segmentation map.
*   **Why "U-Net"?** The architecture diagram looks like the letter **U** — encoder goes down, decoder goes up.

### Key Takeaways
1.  Encoder: [Conv+ReLU] × 2 → Max Pool, repeated. Decoder: TransConv → Skip concat → [Conv+ReLU] × 2, repeated.
2.  Skip connections concatenate (not add) encoder features with decoder features.
3.  Final 1×1 conv maps to $n_{\text{classes}}$ channels; argmax per pixel gives the segmentation map.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Encoder Block** | [Conv+ReLU] × 2 → Max Pool. Repeated to compress spatial dims. | [Conv+ReLU] × 2 → Max Pool. يتكرر لضغط الأبعاد المكانية. |
| **Decoder Block** | TransConv → Skip concat → [Conv+ReLU] × 2. Repeated to expand. | TransConv → تجميع قافز → [Conv+ReLU] × 2. يتكرر للتوسيع. |
| **Skip Connection** | Concatenate encoder activations to decoder (not element-wise add). | تجميع تنشيطات المرمّز مع المفكّك (ليس جمع عنصري). |
| **Final Output** | 1×1 conv → $H \times W \times n_{\text{classes}}$. Argmax → segmentation map. | طي 1×1 → $H \times W \times n_{\text{classes}}$. Argmax → خريطة التقسيم. |
| **U-Shape** | Encoder descends, decoder ascends → looks like "U." | المرمّز ينزل، المفكّك يصعد → يشبه حرف "U." |

---

# Overall Summary

## Course 4, Week 3 — Key Concepts at a Glance

| # | Topic | Core Idea |
| :--- | :--- | :--- |
| 1 | Object Localization | Extend classifier with $[p_c, b_x, b_y, b_h, b_w, c_1, c_2, c_3]$. Loss depends on $p_c$. |
| 2 | Landmark Detection | Output $(l_x, l_y)$ for key points. Applications: face recognition, AR, pose estimation. |
| 3 | Object Detection | Sliding windows: slide classifier at multiple scales. Accurate but slow with ConvNets. |
| 4 | Conv Implementation of Sliding Windows | Replace FC with conv layers → one forward pass for all window positions. [Sermanet et al., 2014] |
| 5 | Bounding Box Predictions (YOLO) | $S \times S$ grid, each cell predicts bbox + class. Relative coordinates. Real-time. [Redmon et al., 2015] |
| 6 | Intersection over Union | IoU = intersection area / union area. Threshold $\geq 0.5$ for "correct." |
| 7 | Non-Max Suppression | Discard low $p_c$ → greedily pick highest → suppress high-IoU neighbors. Per-class. |
| 8 | Anchor Boxes | Predefined shapes per cell → detect multiple objects. Object → best-matching anchor (IoU). |
| 9 | YOLO Algorithm | Training: $S \times S \times A \times (5+K)$ labels. Prediction: forward pass → NMS per class. |
| 10 | Region Proposals (Optional) | R-CNN → Fast R-CNN → Faster R-CNN. Two-stage: propose then classify. YOLO is single-stage. |
| 11 | Semantic Segmentation | Per-pixel classification. Encoder-decoder architecture. Applications: self-driving, medical. |
| 12 | Transpose Convolutions | Learnable upsampling: each input value × filter → place on output → sum overlaps. |
| 13 | U-Net Intuition | Encoder compresses, decoder expands. Skip connections provide fine-grained spatial detail. |
| 14 | U-Net Architecture | [Conv+ReLU]×2 → Pool (encoder). TransConv → Skip concat → [Conv+ReLU]×2 (decoder). 1×1 conv → segmentation map. [Ronneberger et al., 2015] |