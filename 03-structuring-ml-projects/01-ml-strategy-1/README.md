# Deep Learning Specialization — Course 3, Week 1: ML Strategy (Part 1)

## Lecture 1: ML Strategy — Why ML Strategy

### Detailed Lecture Summary
*   **The Problem:** When a deep learning system isn't performing well (e.g., 90% accuracy cat classifier), there are many possible improvements: collect more data, collect more diverse data, train longer, try Adam, try a bigger/smaller network, add dropout, add L2 regularization, change architecture, etc.
*   **Risk of Poor Choices:** Choosing the wrong direction can waste months of effort. Some teams have spent 6 months collecting more data only to find it barely improved performance.
*   **Goal of ML Strategy:** Teach quick and effective ways to analyze a machine learning problem to identify the most promising directions to try, and safely discard unproductive ideas.
*   **Deep Learning Changed the Game:** ML strategy is evolving because the things you can do with deep learning algorithms differ from previous-generation ML algorithms.

### Key Takeaways
1.  **Don't guess randomly** — use structured analysis to decide what to try next.
2.  **Bad choices are expensive** — picking the wrong direction can waste months.
3.  **ML strategy gives you a compass** — systematic diagnostic tools help you focus on what matters.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **The Challenge** | Many options to improve a model; choosing poorly wastes months. | خيارات كثيرة لتحسين النموذج؛ الاختيار الخاطئ يضيع شهوراً. |
| **ML Strategy Goal** | Quick, effective analysis to find the most promising improvements. | تحليل سريع وفعّال لإيجاد التحسينات الأكثر جدوى. |
| **Deep Learning Era** | Strategy differs from traditional ML due to new capabilities and tools. | الاستراتيجية تختلف عن التعلم الآلي التقليدي بسبب القدرات والأدوات الجديدة. |

---

## Lecture 2: ML Strategy — Orthogonalization

### Detailed Lecture Summary
*   **Concept:** Orthogonalization means having controls (knobs) where each one affects only one thing independently — like old TV knobs where one adjusts height, another width, another tilt, etc.
*   **TV Analogy:** If a single knob controlled 0.1×height + 0.3×width − 1.7×trapezoid + 0.8×horizontal position, it would be nearly impossible to tune the TV. Separate knobs for separate effects make tuning practical.
*   **Car Analogy:** A car has steering (direction) and acceleration/braking (speed) as separate controls. A joystick mixing 0.3×steering − 0.8×speed would be unusable.
*   **Four Sequential Goals in Supervised Learning:**
    1.  **Fit training set well** → Knobs: bigger network, better optimizer (Adam), train longer.
    2.  **Fit dev set well** → Knobs: regularization, bigger training set.
    3.  **Fit test set well** → Knobs: bigger dev set (overfitting dev set detected).
    4.  **Perform well in real world** → Knobs: change dev set distribution or cost function.
*   **Early Stopping is Not Orthogonal:** It simultaneously affects training set fit (stops early, fits less) and dev set performance (can improve generalization). This makes it harder to reason about, though it's not a bad technique.

### Key Takeaways
1.  **One knob, one effect** — orthogonal controls make tuning tractable.
2.  **Diagnose first, then tune** — identify which of the four stages is the bottleneck, then use the corresponding knobs.
3.  **Early stopping mixes concerns** — it affects both bias and variance simultaneously, making analysis harder.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Orthogonalization** | Each control should ideally affect only one aspect of the system. | كل عنصر تحكم يجب أن يؤثر مثالياً على جانب واحد فقط من النظام. |
| **4 Sequential Goals** | (1) Fit train → (2) Fit dev → (3) Fit test → (4) Real-world performance. | (1) ملاءمة التدريب → (2) ملاءمة التطوير → (3) ملاءمة الاختبار → (4) الأداء الحقيقي. |
| **Training Set Knobs** | Bigger network, better optimizer, train longer. | شبكة أكبر، محسّن أفضل، تدريب أطول. |
| **Dev Set Knobs** | Regularization, more training data. | التنظيم، المزيد من بيانات التدريب. |
| **Test Set Knobs** | Bigger dev set (if overfitting dev set). | مجموعة تطوير أكبر (في حالة الإفراط في ملاءمة مجموعة التطوير). |
| **Real-World Knobs** | Change dev/test distribution or cost function. | تغيير توزيع التطوير/الاختبار أو دالة التكلفة. |

---

## Lecture 3: Setting Up Your Goal — Single Number Evaluation Metric

### Detailed Lecture Summary
*   **The Idea-Code-Experiment Loop:** ML is an empirical process — you have an idea, code it up, run the experiment, and use the result to refine your ideas.
*   **Why a Single Metric?** If classifier A has better recall and classifier B has better precision, it's unclear which is better. A single number lets you immediately rank classifiers.
*   **Precision vs. Recall:**
    *   **Precision:** Of examples classified as cats, what % actually are cats?
    *   **Recall:** Of all actual cats, what % were correctly recognized?
*   **F1 Score:** The harmonic mean of precision and recall: $F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}}$. Provides a single number combining both metrics.

    | Classifier | Precision | Recall | F1 Score |
    | :--- | :--- | :--- | :--- |
    | A | 95% | 90% | **92.4%** |
    | B | 98% | 85% | 91.0% |

    → F1 immediately picks classifier A.

*   **Multi-Geography Example:** If you track error across US, China, India, Other — 4 numbers are hard to compare. Computing the **average** gives a single number for quick comparison.

    | Algorithm | US | China | India | Other | **Average** |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | A | 3% | 7% | 5% | 9% | 6% |
    | B | 5% | 6% | 5% | 10% | 6.5% |
    | **C** | **2%** | **3%** | **4%** | **5%** | **3.5%** |
    | D | 5% | 8% | 7% | 2% | 5.25% |
    | E | 4% | 5% | 2% | 4% | 3.75% |
    | F | 7% | 11% | 8% | 12% | 9.5% |

    → Average immediately picks algorithm C (3.5%).
*   **Speed of Iteration:** A dev set + single number evaluation metric dramatically speeds up the iteration cycle.

### Key Takeaways
1.  **Single metric = faster decisions** — immediately tells you which classifier is better.
2.  **F1 Score** combines precision and recall into one number via the harmonic mean.
3.  **Average across geographies/segments** when you have per-segment metrics.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Single Metric** | Use one number to quickly compare classifiers and iterate faster. | استخدم رقماً واحداً لمقارنة المصنفات بسرعة والتكرار بشكل أسرع. |
| **Precision** | Of predicted cats, what % are actually cats? | من القطط المتوقعة، ما النسبة المئوية التي هي قطط فعلاً؟ |
| **Recall** | Of actual cats, what % were correctly identified? | من القطط الفعلية، ما النسبة المئوية التي تم تحديدها بشكل صحيح؟ |
| **F1 Score** | $F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}}$ — harmonic mean of P and R. | $F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}}$ — المتوسط التوافقي لـ P و R. |

---

## Lecture 4: Setting Up Your Goal — Satisficing and Optimizing Metric

### Detailed Lecture Summary
*   **Problem:** Not all metrics can be easily combined into one formula. For example, a combined metric like:

    $$\text{cost} = \text{accuracy} - 0.5 \times \text{running time}$$

    feels artificial and unnatural — it's unclear how to weight the tradeoff.
*   **Solution:** Designate one metric as the **optimizing metric** (maximize/minimize it) and the rest as **satisficing metrics** (just need to pass a threshold).
*   **Example 1 — Cat Classifier:**

    | Classifier | Accuracy | Running time |
    | :--- | :--- | :--- |
    | A | 90% | 80ms |
    | **B** | **92%** | **95ms** |
    | C | 95% | 1,500ms |

    *   Accuracy = optimizing metric (maximize).
    *   Running time ≤ 100ms = satisficing metric.
    *   Pick the classifier with best accuracy among those under 100ms → Classifier B wins (C is eliminated by the satisficing constraint).
*   **Example 2 — Wake Word / Trigger Word:**
    *   Accuracy of wake-up detection = optimizing metric (maximize).
    *   False positives ≤ 1 per 24 hours = satisficing metric.
*   **General Rule:** With $N$ metrics: pick **1** as optimizing, and **$N-1$** as satisficing.

### Key Takeaways
1.  **Optimizing metric** — the one you try to make as good as possible.
2.  **Satisficing metric** — must meet a threshold, but beyond that, you don't optimize further.
3.  **General pattern:** 1 optimizing + $(N-1)$ satisficing metrics.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Optimizing Metric** | The one metric you try to maximize (or minimize). | المقياس الذي تحاول تعظيمه (أو تقليله). |
| **Satisficing Metric** | Must meet a threshold; beyond that, doesn't matter. Example: latency ≤ 100ms. | يجب أن يحقق حداً معيناً؛ بعد ذلك لا يهم. مثال: زمن الاستجابة ≤ 100 ملّي ثانية. |
| **General Rule** | $N$ metrics → 1 optimizing + $(N-1)$ satisficing. | $N$ مقاييس → 1 للتحسين + $(N-1)$ للرضا. |

---

## Lecture 5: Setting Up Your Goal — Train/Dev/Test Distributions

### Detailed Lecture Summary
*   **Critical Rule:** Dev and test sets must come from the **same distribution**.
*   **Bad Example:** Dev set from US, UK, Europe, South America; Test set from India, China, Asia, Australia. The team optimizes for months on the dev set, then discovers the test set is very different → wasted effort.
*   **Bullseye Analogy:** The dev set + evaluation metric = target/bullseye. If the dev and test sets are from different distributions, it's like spending months aiming at one target then being told the real target is somewhere else.
*   **Real-World Story:** A loan approval team optimized for medium-income zip codes for months, then was asked to evaluate on low-income zip codes — totally different distribution. 3 months wasted.
*   **Best Practice:** Take all available data, randomly shuffle it into dev and test sets so both contain data from all sources/regions.
*   **Guideline:** Choose dev and test sets to reflect data you expect in the future and consider important.

*   **Train / Dev / Test Sets — Definitions & Differences:**

    | Set | Purpose | Used For | English | Arabic |
    | :--- | :--- | :--- | :--- | :--- |
    | **Training set** | Learn the model parameters (weights) | Running gradient descent / backpropagation | The data the model actually trains on. | البيانات التي يتدرب عليها النموذج فعلياً. |
    | **Dev set** (validation) | Tune hyperparameters & select the best model | Comparing classifiers, early stopping decisions | A held-out set to evaluate ideas and pick the winner — defines "where you aim." | مجموعة محتجزة لتقييم الأفكار واختيار الأفضل — تحدد "أين تصوّب." |
    | **Test set** | Estimate final real-world performance | One-time unbiased evaluation before deployment | Used **only once** at the end to confirm performance; never tune on it. | تُستخدم **مرة واحدة** في النهاية لتأكيد الأداء؛ لا تُضبط عليها أبداً. |

### Key Takeaways
1.  **Same distribution for dev and test** — always randomly shuffle all data into both sets.
2.  **Dev set = target** — defines what you're aiming at. Make sure it matches the real target.
3.  **Mismatched distributions waste months** of optimization effort.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Same Distribution** | Dev and test sets must come from the same distribution. Shuffle all data together. | مجموعات التطوير والاختبار يجب أن تأتي من نفس التوزيع. اخلط جميع البيانات معاً. |
| **Bullseye Analogy** | Dev set + metric = target. Different distributions = moving the target after months of work. | مجموعة التطوير + المقياس = الهدف. توزيعات مختلفة = نقل الهدف بعد أشهر من العمل. |
| **Best Practice** | Choose dev/test data reflecting the future data you care about. | اختر بيانات التطوير/الاختبار التي تعكس البيانات المستقبلية التي تهتم بها. |

---

## Lecture 6: Setting Up Your Goal — Size of the Dev and Test Sets

### Detailed Lecture Summary
*   **Old Rule of Thumb:** 70/30 (train/test) or 60/20/20 (train/dev/test). Reasonable when total data was 100–10,000 examples.
*   **Modern Deep Learning Era:** With 1,000,000+ examples, use 98% train / 1% dev / 1% test. 1% of 1M = 10,000 examples, which is usually plenty for dev and test.
*   **Dev Set Purpose:** Evaluate different ideas and pick the best algorithm. Set it big enough for this purpose.
*   **Test Set Purpose:** Give high confidence in final system performance. Set it big enough for this purpose — could be 10,000, 100,000, etc.
*   **No Test Set?** Sometimes acceptable (train + dev only), but not recommended. If you're iterating on a "test set," call it a dev set honestly. Having a true test set gives an unbiased estimate before deployment.

### Key Takeaways
1.  **Old splits (70/30, 60/20/20) don't apply** at scale — use much more data for training.
2.  **Dev set:** Big enough to compare algorithms. **Test set:** Big enough for confidence in final performance.
3.  **Having a test set** is recommended for an unbiased final evaluation.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Old Rule** | 70/30 or 60/20/20 — for small datasets (100–10K). | 70/30 أو 60/20/20 — لمجموعات البيانات الصغيرة (100–10 آلاف). |
| **Modern Rule** | 98/1/1 or similar — deep learning needs more training data. | 98/1/1 أو ما شابه — التعلم العميق يحتاج بيانات تدريب أكثر. |
| **Dev Set Size** | Big enough to compare algorithms and pick the best one. | كبيرة بما يكفي لمقارنة الخوارزميات واختيار الأفضل. |
| **Test Set Size** | Big enough to give confidence in final system performance. | كبيرة بما يكفي لإعطاء ثقة في أداء النظام النهائي. |

---

## Lecture 7: Setting Up Your Goal — When to Change Dev/Test Sets and Metrics

### Detailed Lecture Summary
*   **Scenario 1 — Metric Doesn't Capture Preferences:**
    *   Algorithm A: 3% error but lets through pornographic images. Algorithm B: 5% error, no porn.
    *   The error metric prefers A, but users and business prefer B.
    *   **Original error metric** (treats all misclassifications equally):

        $$Error = \frac{1}{m_{dev}} \sum_{i=1}^{m_{dev}} \mathbb{1}(\hat{y}^{(i)} \neq y^{(i)})$$

        This simply counts the fraction of misclassified examples — it weights pornographic and non-pornographic errors the same.

    *   **Fix — Weighted error metric** (penalizes pornographic misclassifications):

        $$Error = \frac{1}{\sum_i w^{(i)}} \sum_{i=1}^{m_{dev}} w^{(i)} \cdot \mathbb{1}(\hat{y}^{(i)} \neq y^{(i)})$$

        where $w^{(i)} = 1$ if $x^{(i)}$ is non-porn, and $w^{(i)} = 10$ (or 100) if $x^{(i)}$ is porn. This makes the error go up much more when the algorithm misclassifies a pornographic image as a cat. The normalizer $\sum_i w^{(i)}$ keeps the error between 0 and 1.
*   **Scenario 2 — Dev/Test Set Doesn't Reflect Real Data:**
    *   Algorithm evaluated on high-quality internet images, but users upload blurry, poorly framed photos.
    *   Algorithm A does better on dev/test but worse on real user data.
    *   **Fix:** Change dev/test set to include data that reflects real user uploads.
*   **Two-Step Approach (Orthogonalization):**
    1.  **Define the metric** (place the target) — a separate decision.
    2.  **Optimize the metric** (aim at the target) — a separate step.
*   **Practical Advice:** Don't run too long without an evaluation metric and dev set — even an imperfect one speeds up iteration. Change it later if needed.

### Key Takeaways
1.  **If the metric ranks algorithms wrong, change the metric** — add weights, modify the formula.
2.  **If the dev/test set doesn't reflect real-world data, change the data**.
3.  **Separate placing the target from aiming at the target** — define metric first, then optimize.
4.  **Don't wait for the perfect metric** — set one up quickly, iterate, and refine later.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Wrong Ranking** | If metric prefers the wrong algorithm, redefine the metric (e.g., add weights). | إذا فضّل المقياس الخوارزمية الخاطئة، أعد تعريف المقياس (مثلاً: أضف أوزاناً). |
| **Wrong Data** | If dev/test doesn't match real-world data, change the dev/test set. | إذا لم تتطابق التطوير/الاختبار مع البيانات الحقيقية، غيّر مجموعة التطوير/الاختبار. |
| **Two-Step Process** | Step 1: Define metric (place target). Step 2: Optimize (aim at target). | الخطوة 1: حدد المقياس (ضع الهدف). الخطوة 2: حسّن (صوّب نحو الهدف). |
| **Practical** | Set up a metric quickly; don't wait for perfection. Refine later. | أعدّ مقياساً بسرعة؛ لا تنتظر الكمال. حسّنه لاحقاً. |

---

## Lecture 8: Comparing to Human-Level Performance — Why Human-Level Performance?

### Detailed Lecture Summary
*   **Two Reasons for Comparing to Human Performance:**
    1.  Deep learning is now competitive with human performance on many tasks, making the comparison natural.
    2.  The design workflow is more efficient when working on tasks humans can also do.
*   **Progress Curve:** Accuracy improves rapidly while below human-level performance, then slows down after surpassing it. Performance asymptotically approaches **Bayes' Optimal Error** — the theoretically best possible error for any function mapping x → y.
*   **Bayes' Optimal Error:** The best possible error. For speech recognition, some audio is too noisy to transcribe correctly; for vision, some images are too blurry. So Bayes' error is often > 0%.
*   **Why Progress Slows After Surpassing Humans:**
    1.  Human-level performance is often close to Bayes' error (especially for natural perception tasks), so there's little room left.
    2.  Tools available while below human performance become harder to use once you surpass it:
        *   **Get labeled data from humans** — humans can label examples for you.
        *   **Manual error analysis** — examine what humans get right but the algorithm gets wrong.
        *   **Bias/variance analysis** — human-level error serves as proxy for Bayes' error.

### Key Takeaways
1.  **Bayes' Optimal Error** is the theoretical ceiling — no algorithm can surpass it.
2.  **Tools below human-level** (labeling, error analysis, bias/variance diagnostics) stop working well once you surpass humans.
3.  **Natural perception tasks** (vision, speech, NLP) are where humans excel and where comparing to human performance is most useful.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Bayes' Optimal Error** | Best possible error for any function mapping x → y. Can be > 0%. | أفضل خطأ ممكن لأي دالة تربط x بـ y. قد يكون > 0%. |
| **Progress Curve** | Rapid improvement below human-level, slows down after surpassing it. | تحسن سريع تحت مستوى الأداء البشري، يتباطأ بعد تجاوزه. |
| **Tools Below Human** | Get labels from humans, manual error analysis, bias/variance analysis. | الحصول على تسميات من البشر، تحليل الأخطاء اليدوي، تحليل الانحياز/التباين. |
| **After Surpassing** | Less headroom, fewer diagnostic tools available. | مساحة أقل للتحسين، أدوات تشخيصية أقل متاحة. |

---

## Lecture 9: Comparing to Human-Level Performance — Avoidable Bias

### Detailed Lecture Summary
*   **Concept:** Use human-level error as a proxy for Bayes' error to determine whether to focus on bias or variance.
*   **Classic Bias/Variance Diagnostic Table (from slides):**

    | Scenario | Training Error | Dev Error | Diagnosis |
    | :--- | :--- | :--- | :--- |
    | 1 | 1% | 11% | High variance |
    | 2 | 15% | 16% | High bias |
    | 3 | 15% | 30% | High bias + High variance |
    | 4 | 0.5% | 1% | Low bias, Low variance |

*   **Example 1:** Human error = 1%, Training error = 8%, Dev error = 10%.
    *   Avoidable bias = 8% − 1% = **7%** (large). Variance = 10% − 8% = **2%** (smaller).
    *   → Focus on **bias reduction**: bigger network, train longer.
*   **Example 2:** Human error = 7.5%, Training error = 8%, Dev error = 10%.
    *   Avoidable bias = 8% − 7.5% = **0.5%** (small). Variance = 10% − 8% = **2%** (larger).
    *   → Focus on **variance reduction**: regularization, more data.
*   **Avoidable Bias** and **Variance** — the two key diagnostic quantities:

    $$\text{Avoidable Bias} = \text{Training Error} - \text{Human-level Error}$$

    (where Human-level Error ≈ Bayes' Error). Represents how much improvement is possible on the training set without overfitting.

    $$\text{Variance} = \text{Dev Error} - \text{Training Error}$$

    Represents the generalization gap.
*   **Key Insight:** The same training error (8%) leads to opposite strategies depending on where Bayes' error lies.

### Key Takeaways
1.  **Avoidable bias = Training error − Human-level error** (proxy for Bayes' error).
2.  **Variance = Dev error − Training error**.
3.  **Compare the two** — focus on whichever is larger.
4.  **Context matters** — the same training error can mean bias problem or variance problem depending on Bayes' error.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Avoidable Bias** | Training error − Human-level error. How much the training set fit can improve. | خطأ التدريب − خطأ المستوى البشري. مقدار التحسن الممكن في ملاءمة مجموعة التدريب. |
| **Variance** | Dev error − Training error. The generalization gap. | خطأ التطوير − خطأ التدريب. فجوة التعميم. |
| **Bias Reduction** | Bigger network, train longer, better optimizer. | شبكة أكبر، تدريب أطول، محسّن أفضل. |
| **Variance Reduction** | Regularization, more training data. | التنظيم، المزيد من بيانات التدريب. |

---

## Lecture 10: Comparing to Human-Level Performance — Understanding Human-Level Performance

### Detailed Lecture Summary
*   **Multiple Definitions of Human-Level Error:**
    *   Typical human: 3% error.
    *   Typical doctor: 1% error.
    *   Experienced doctor: 0.7% error.
    *   Team of experienced doctors: 0.5% error.
*   **For Bayes' Error Proxy:** Use the **best** human performance (0.5%) because Bayes' error ≤ 0.5% (since a team achieves it). This is the most useful definition for bias/variance analysis.
*   **For Deployment/Publishing:** Surpassing a single doctor (1%) may be sufficient to argue for deploying a system.
*   **When Definition Matters:**
    *   **Training error = 5%, Dev error = 6%:** Avoidable bias ≈ 4–4.5% >> Variance = 1%. Definition doesn't matter — clearly a bias problem.
    *   **Training error = 1%, Dev error = 5%:** Avoidable bias ≈ 0–0.5% << Variance = 4%. Definition doesn't matter — clearly a variance problem.
    *   **Training error = 0.7%, Dev error = 0.8%:** Avoidable bias = 0.2%, Variance = 0.1%. **Now it matters** — using 0.5% (team of doctors) correctly identifies bias as the bigger issue. Using 0.7% (single experienced doctor) would give avoidable bias ≈ 0%, missing the opportunity.
*   **Why Progress Slows Near Human-Level:** When errors are very small (0.7% vs 0.8%), it's hard to tell whether the gap is bias or variance without a precise Bayes' error estimate.

### Key Takeaways
1.  **For bias/variance analysis, use the best human performance** as proxy for Bayes' error.
2.  **The definition matters most when errors are very small** and close to human-level.
3.  **Progress gets harder near human-level** because bias and variance become harder to distinguish.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Best Human = Bayes' Proxy** | Use the best achievable human performance (e.g., team of doctors at 0.5%). | استخدم أفضل أداء بشري قابل للتحقيق (مثلاً: فريق أطباء بنسبة 0.5%). |
| **When It Matters** | When training error is very close to human-level (e.g., 0.7% vs 0.8%). | عندما يكون خطأ التدريب قريباً جداً من المستوى البشري (مثلاً: 0.7% مقابل 0.8%). |
| **Progress Slows** | Near human-level, it's hard to distinguish bias from variance. | بالقرب من المستوى البشري، يصعب التمييز بين الانحياز والتباين. |

---

## Lecture 11: Comparing to Human-Level Performance — Surpassing Human-Level Performance

### Detailed Lecture Summary
*   **Easier Example (Below Human-Level):**
    *   Team of humans: 0.5%, Single human: 1%.
    *   Algorithm: 0.6% training error, 0.8% dev error.
    *   Bayes' error estimate = 0.5% (team of doctors).

    $$\text{Avoidable Bias} = 0.6\% - 0.5\% = 0.1\%$$

    $$\text{Variance} = 0.8\% - 0.6\% = 0.2\%$$

    → Variance (0.2%) > Avoidable Bias (0.1%) → focus on variance reduction.

*   **Harder Example (Surpassed Human-Level):**
    *   Team of humans: 0.5%, Single human: 1%.
    *   Algorithm: 0.3% training error, 0.4% dev error.
    *   Is avoidable bias 0.2%? Or is Bayes' error actually 0.1% or 0.3%? **Hard to tell** — we've surpassed all human benchmarks.
*   **Problems Where ML Surpasses Humans:**
    *   Online advertising (click prediction).
    *   Product recommendations.
    *   Logistics (travel time prediction).
    *   Loan approval prediction.
    *   **Common traits:** Structured data (databases), not natural perception; access to massive datasets far exceeding what any human could review.
*   **Natural Perception Tasks:** Speech recognition, some computer vision, some medical tasks (ECG reading, skin cancer, narrow radiology) — ML is catching up and sometimes surpassing, but it's harder because humans are very good at these.
*   **Why It's Hard:** Once you surpass humans, you lose the tools (labeling, error analysis, bias/variance diagnostics) that guided progress below human-level.

### Key Takeaways
1.  **Surpassing humans is feasible** — especially on structured data with massive datasets.
2.  **Natural perception tasks** (vision, speech) are harder to surpass humans on.
3.  **After surpassing humans**, diagnostic tools (labeling, error analysis, bias/variance) become less useful.
4.  **Not impossible to keep improving**, but the path forward is less clear.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Structured Data Tasks** | Ads, recommendations, logistics, loans — ML surpasses humans easily. | إعلانات، توصيات، لوجستيات، قروض — التعلم الآلي يتفوق على البشر بسهولة. |
| **Natural Perception** | Vision, speech, medical — harder to surpass humans due to human expertise. | رؤية، كلام، طب — أصعب في تجاوز البشر بسبب الخبرة البشرية. |
| **Key Enablers** | Massive structured datasets that no human could review entirely. | مجموعات بيانات منظمة ضخمة لا يمكن لأي إنسان مراجعتها بالكامل. |
| **Post-Surpass Challenge** | Fewer diagnostic tools; unclear how much improvement is still possible. | أدوات تشخيصية أقل؛ غير واضح مقدار التحسن الممكن. |

---

## Lecture 12: Comparing to Human-Level Performance — Improving Your Model Performance

### Detailed Lecture Summary
*   **Two Fundamental Assumptions for Good Supervised Learning:**
    1.  You can **fit the training set well** (low avoidable bias).
    2.  Training performance **generalizes well** to dev/test (low variance).
*   **Systematic Process:**
    1.  Compute avoidable bias = Training error − Human-level error (proxy for Bayes' error).
    2.  Compute variance = Dev error − Training error.
    3.  Focus on whichever is larger.
*   **Bias Reduction Tactics:**
    *   Train a bigger network.
    *   Train longer or use better optimization (momentum, RMSProp, Adam).
    *   Try different neural network architectures / hyperparameters.
*   **Variance Reduction Tactics:**
    *   Get more training data.
    *   Regularization (L2, dropout, data augmentation).
    *   Try different neural network architectures / hyperparameters.
*   **Orthogonalization in Action:** Use separate sets of knobs for bias vs. variance — don't mix them.
*   **Decision Flowchart (from slides):**

    ```
    Human-level error  ──┐
                         ├─ Gap = Avoidable Bias ──→  • Train bigger model
    Training error     ──┘                             • Train longer / better optimizer
                         ├─ Gap = Variance      ──→  • More data
    Dev error          ──┘                             • Regularization
                                                       • NN architecture / hyperparameters search
    ```

### Key Takeaways
1.  **Two assumptions:** low avoidable bias + low variance.
2.  **Bias knobs:** bigger model, longer training, better optimizers, architecture search.
3.  **Variance knobs:** more data, regularization, architecture search.
4.  **Systematic approach** beats randomly trying things — measure avoidable bias and variance, then act accordingly.

### Summary Table

| Concept | English Details | Arabic Details |
| :--- | :--- | :--- |
| **Two Assumptions** | (1) Fit training well (low avoidable bias). (2) Generalize well (low variance). | (1) ملاءمة التدريب جيداً (انحياز قابل للتجنب منخفض). (2) تعميم جيد (تباين منخفض). |
| **Bias Reduction** | Bigger network, train longer, Adam optimizer, architecture search. | شبكة أكبر، تدريب أطول، محسّن Adam، بحث في البنية. |
| **Variance Reduction** | More data, L2 regularization, dropout, data augmentation, architecture search. | المزيد من البيانات، تنظيم L2، إسقاط عشوائي، زيادة البيانات، بحث في البنية. |
| **Systematic Process** | Measure avoidable bias and variance → focus on the larger one. | قياس الانحياز القابل للتجنب والتباين → التركيز على الأكبر. |

---

# Overall Week 1 Summary

| # | Lecture | Core Idea |
| :--- | :--- | :--- |
| 1 | Why ML Strategy | Structured analysis saves months vs. randomly trying improvements. |
| 2 | Orthogonalization | One knob per effect — diagnose the bottleneck, then use the right knob. |
| 3 | Single Number Evaluation Metric | One metric (e.g., F1) speeds up the idea→experiment→iterate loop. |
| 4 | Satisficing & Optimizing Metric | 1 optimizing + $(N-1)$ satisficing metrics for multi-criteria decisions. |
| 5 | Train/Dev/Test Distributions | Dev and test sets must come from the same distribution. |
| 6 | Size of Dev and Test Sets | Modern: 98/1/1 split at scale; size dev/test for their purpose, not by fixed %. |
| 7 | When to Change Metrics/Data | Change metric if it ranks wrong; change dev/test if data doesn't match reality. |
| 8 | Why Human-Level Performance | Bayes' error ceiling; diagnostic tools work while below human-level. |
| 9 | Avoidable Bias | Avoidable bias = train error − human error; variance = dev error − train error. |
| 10 | Understanding Human-Level Performance | Use best human performance as Bayes' proxy; definition matters near human-level. |
| 11 | Surpassing Human-Level Performance | Easier on structured data; harder on perception; fewer tools after surpassing. |
| 12 | Improving Model Performance | Measure avoidable bias & variance → apply bias or variance reduction tactics. |