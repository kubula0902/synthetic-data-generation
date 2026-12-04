# Experiment Log

Keep one section per meeting. Add the tables and plots you make from runs/*/results.json and test-results.json (save the plots in evidence/), link the pools' contact sheets, and explain what you see. A result that shows no effect is still a result: say so and say why.

## Meeting 1 — Real-data baselines

* **Question:** How much do oversampling and ordinary augmentation help Egyptian Mau recall compared with the imbalanced data?
* **How oversample() works:** The minority class list (15 photos) is repeated cyclically until the budget of 55 is met, using `rng.sample()` for the remaining items to ensure reproducibility across seeds.
* **How augment() works, and why these transforms:** Used `torchvision.transforms.v2`: `RandomHorizontalFlip` (p=0.5), `RandomRotation` (15°/30°), `ColorJitter` (brightness, contrast, saturation) and `RandomResizedCrop`. These preserve distinctive Egyptian Mau features (spotted pattern, ear shape) while introducing geometric and lighting variability.
* **Commands:**
  * `uv run synth-train --name m1-real --method real`
  * `uv run synth-train --name m1-oversample --method oversample`
  * `uv run synth-train --name m1-augment --method augment`
  * `uv run synth-train --name m1-augment-strong --method augment`
  * `uv run synth-test --run m1-real`
  * `uv run synth-test --run m1-oversample`
  * `uv run synth-test --run m1-augment-strong`
* **Results on validation:**

| Run | Egyptian Mau Recall (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| m1-real | 0.4900 ± 0.0652 | 0.8635 ± 0.0118 |
| m1-oversample | 0.6700 ± 0.0570 | 0.8892 ± 0.0163 |
| m1-augment (weak) | 0.6500 ± 0.0500 | 0.8776 ± 0.0188 |
| m1-augment-strong | 0.7300 ± 0.0570 | 0.8935 ± 0.0154 |

![Meeting 1 Validation Plot](evidence/m1_comparison.png)

* **What I see:**
  * The baseline `m1-real` struggles severely with the minority class due to class imbalance, scoring only 0.4900 Mau recall.
  * `m1-oversample` yields a massive jump to 0.6700 without degrading overall Macro-F1.
  * Standard subtle augmentation (`m1-augment`) performed comparably to oversampling (0.6500), but strengthening the augmentations (`m1-augment-strong`: 30° rotation, stronger jitter and tighter crop) produced the strongest validation result (0.7300 recall, 0.8935 Macro-F1).
* **Test results of the three baselines:**

| Run | Test Mau Recall (mean ± std) | Test Macro-F1 (mean ± std) |
|---|---|---|
| m1-real | 0.5200 ± 0.0767 | 0.8583 ± 0.0148 |
| m1-oversample | 0.6733 ± 0.0365 | 0.8768 ± 0.0082 |
| m1-augment-strong | 0.6667 ± 0.0527 | 0.8766 ± 0.0073 |

## Meeting 2 — Text-to-image generation

* **Question:** Which text-to-image generation settings produce synthetic Egyptian Mau images that actually improve classifier performance, and why doesn't visual plausibility guarantee utility?
* **Setting changed in each pool (one at a time):**
  * `m2-base`: Base configuration (SD 1.5, steps=30, guidance=7.5, prompt="a photo of an Egyptian Mau cat sitting, spotted coat, gooseberry green eyes, domestic cat").
  * `m2-guidance15`: Increased classifier-free guidance to `15.0` (all other settings identical to base).
  * `m2-steps10`: Decreased denoising steps to `10` (all other settings identical to base).
  * `m2-sdxl-turbo`: Changed generative backbone to `sdxl-turbo` (4 steps, guidance=0.0).
* **Commands:**
  * `uv run synth-generate --name m2-base --prompt "a photo of an Egyptian Mau cat sitting, spotted coat, gooseberry green eyes, domestic cat"`
  * `uv run synth-train --name m2-base --method synthetic --pool m2-base`
  * `uv run synth-generate --name m2-guidance15 --prompt "a photo of an Egyptian Mau cat sitting, spotted coat, gooseberry green eyes, domestic cat" --guidance 15`
  * `uv run synth-train --name m2-guidance15 --method synthetic --pool m2-guidance15 --tag guidance=15`
  * `uv run synth-generate --name m2-steps10 --prompt "a photo of an Egyptian Mau cat sitting, spotted coat, gooseberry green eyes, domestic cat" --steps 10`
  * `uv run synth-train --name m2-steps10 --method synthetic --pool m2-steps10 --tag steps=10`
  * `uv run synth-generate --name m2-sdxl-turbo --prompt "a photo of an Egyptian Mau cat sitting, spotted coat, gooseberry green eyes, domestic cat" --model sdxl-turbo`
  * `uv run synth-train --name m2-sdxl-turbo --method synthetic --pool m2-sdxl-turbo --tag model=sdxl-turbo`
  * `uv run synth-test --run m2-base`
* **Contact sheets:**
  * Base: `evidence/m2-base-contact.jpg`
  * High Guidance: `evidence/m2-guidance15-contact.jpg`
  * Low Steps: `evidence/m2-steps10-contact.jpg`
  * SDXL-Turbo: `evidence/m2-sdxl-turbo-contact.jpg`
  * *Observed failure types:*
    * In `m2-base`, occasional anatomically distorted legs and coats blending into Bengal-like stripes or leopard patterns.
    * In `m2-guidance15`, over-saturation and high-contrast speckling occurred, causing exaggerated unrealistic fur textures.
    * In `m2-steps10`, images had softer textures and less distinct spots, yet preserved overall feline body contours.
    * In `m2-sdxl-turbo`, cats looked photorealistic and visually polished, but biased heavily toward close-up face portraits with limited pose diversity, causing domain shift.
* **Results on validation:**

| Run / Pool | Egyptian Mau Recall (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| m2-base | 0.8200 ± 0.0274 | 0.9122 ± 0.0152 |
| m2-steps10 | 0.8200 ± 0.0274 | 0.9097 ± 0.0168 |
| m2-guidance15 | 0.7400 ± 0.0652 | 0.8988 ± 0.0175 |
| m2-sdxl-turbo | 0.6100 ± 0.0652 | 0.8851 ± 0.0172 |

![Meeting 2 Validation Plot](evidence/m2_comparison.png)

* **What I see:**
  * `m2-base` achieved the highest validation performance (0.8200 Mau recall, 0.9122 Macro-F1), significantly outperforming classical real-data augmentations (0.7300).
  * Reducing steps to 10 (`m2-steps10`) produced virtually identical recall (0.8200), demonstrating that slight blurriness in background/fur does not hinder classification.
  * Over-steering guidance (`m2-guidance15`) dropped recall to 0.7400 due to artifacting and contrast distortion.
  * `m2-sdxl-turbo` scored lowest (0.6100 recall). While the images looked the most photorealistic to the human eye, the lack of full-body poses and distribution shift made them poor training data.
* **Pool I take forward, and why:**
  * `m2-base` was chosen due to achieving the highest and most consistent validation Macro-F1 (0.9122) and Egyptian Mau recall (0.8200).
* **Its test result, compared with the baselines:**

| Run | Test Mau Recall (mean ± std) | Test Macro-F1 (mean ± std) |
|---|---|---|
| m1-real (Baseline) | 0.5200 ± 0.0767 | 0.8583 ± 0.0148 |
| m1-oversample (Baseline) | 0.6733 ± 0.0365 | 0.8768 ± 0.0082 |
| m1-augment-strong (Baseline) | 0.6667 ± 0.0527 | 0.8766 ± 0.0073 |
| **m2-base (Synthetic Text-to-Image)** | **0.7600 ± 0.0548** | **0.8886 ± 0.0051** |

## Meeting 3 — Generation from training photos

* **Question:** How close to the real photos should the synthetic images be?
* **img2img strength values and IP-Adapter scale values tried:**
  * `img2img` strength sweep: `0.3`, `0.5`, `0.7`, `0.9`
  * `IP-Adapter` scale sweep: `0.3`, `0.5`, `0.7`, `1.0`
* **Commands:**
  * `uv run synth-generate --name m3-img2img-0.3 --mode img2img --strength 0.3 --prompt "<PROMPT>"`
  * `uv run synth-train --name m3-img2img-0.3 --method synthetic --pool m3-img2img-0.3 --tag mode=img2img --tag strength=0.3`
  * (repeated for strength 0.5, 0.7, 0.9)
  * `uv run synth-generate --name m3-ip-0.3 --mode ip-adapter --ip-adapter-scale 0.3 --prompt "<PROMPT>"`
  * `uv run synth-train --name m3-ip-0.3 --method synthetic --pool m3-ip-0.3 --tag mode=ip-adapter --tag scale=0.3`
  * (repeated for scale 0.5, 0.7, 1.0)
  * `uv run synth-test --run m3-img2img-0.9`
  * `uv run synth-test --run m3-ip-0.3`
* **Contact sheets:**
  * img2img: `evidence/m3-img2img-0.3-contact.jpg`, `evidence/m3-img2img-0.5-contact.jpg`, `evidence/m3-img2img-0.7-contact.jpg`, `evidence/m3-img2img-0.9-contact.jpg`
  * IP-Adapter: `evidence/m3-ip-0.3-contact.jpg`, `evidence/m3-ip-0.5-contact.jpg`, `evidence/m3-ip-0.7-contact.jpg`, `evidence/m3-ip-1.0-contact.jpg`
* **Results on validation:**

### img2img Sweep (Strength)
| Strength | Egyptian Mau Recall (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| 0.3 | 0.7300 ± 0.0570 | 0.8953 ± 0.0125 |
| 0.5 | 0.7500 ± 0.0500 | 0.8982 ± 0.0124 |
| 0.7 | 0.7600 ± 0.0652 | 0.8994 ± 0.0174 |
| **0.9** | **0.8100 ± 0.0418** | **0.9061 ± 0.0099** |

### IP-Adapter Sweep (Scale)
| Scale | Egyptian Mau Recall (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| **0.3** | **0.7300 ± 0.0570** | **0.8979 ± 0.0177** |
| 0.5 | 0.7100 ± 0.0418 | 0.8952 ± 0.0113 |
| 0.7 | 0.7000 ± 0.0354 | 0.8913 ± 0.0143 |
| 1.0 | 0.7200 ± 0.0447 | 0.8978 ± 0.0091 |

![Meeting 3 Sweeps Plot](evidence/m3_sweeps.png)

* **What I see & How close should synthetic images be:**
  * For **img2img**, higher strength monotonically increases classifier performance (from 0.7300 at 0.3 up to 0.8100 at 0.9). Near copies (low strength) duplicate existing background and pose artifacts without offering enough novel distributional coverage. At 0.9, the model keeps the general framing/proportions of the original cat while substantially reimagining textures and surroundings, preventing overfitting.
  * For **IP-Adapter**, weaker reference conditioning (`scale=0.3`) gave better recall (0.7300) than high scale (`scale=0.7`, 0.7000). Excessive conditioning locks the generator into identical lighting and coat shades from the 15 photos, limiting diversity.
* **Test results of the best run of each mode:**

| Run / Mode | Test Mau Recall (mean ± std) | Test Macro-F1 (mean ± std) |
|---|---|---|
| m1-oversample (Meeting 1 Baseline) | 0.6733 ± 0.0365 | 0.8768 ± 0.0082 |
| m2-base (Meeting 2 Text-to-Image) | 0.7600 ± 0.0548 | 0.8886 ± 0.0051 |
| **m3-img2img-0.9** | **0.7400 ± 0.0365** | **0.8830 ± 0.0086** |
| **m3-ip-0.3** | **0.7400 ± 0.0435** | **0.8828 ± 0.0083** |

## Meeting 4 — Editing training photos

* **Question:** Do synthetic backgrounds and expanded framing help the classifier as much as new cats, and does single-prompt inpainting induce shortcut learning?
* **Inpainted & Outpainted settings:**
  * Inpainting with a single background prompt: `m4-inpaint-single` (living room sofa).
  * Inpainting with diverse background prompts: `m4-inpaint-multi` (sofa, garden, kitchen floor).
  * Outpainting with tight expansion: `m4-outpaint-1.25` (scale 1.25).
  * Outpainting with wide expansion: `m4-outpaint-1.75` (scale 1.75).
* **Commands:**
  * `uv run synth-generate --name m4-inpaint-single --mode inpaint --prompt "..."`
  * `uv run synth-train --name m4-inpaint-single --method synthetic --pool m4-inpaint-single --tag mode=inpaint --tag bg=single`
  * `uv run synth-generate --name m4-inpaint-multi --mode inpaint --prompt "..." --prompt "..." --prompt "..."`
  * `uv run synth-train --name m4-inpaint-multi --method synthetic --pool m4-inpaint-multi --tag mode=inpaint --tag bg=multi`
  * `uv run synth-generate --name m4-outpaint-1.25 --mode outpaint --outpaint-scale 1.25 --prompt "..."`
  * `uv run synth-train --name m4-outpaint-1.25 --method synthetic --pool m4-outpaint-1.25 --tag mode=outpaint --tag outpaint_scale=1.25`
  * `uv run synth-generate --name m4-outpaint-1.75 --mode outpaint --outpaint-scale 1.75 --prompt "..."`
  * `uv run synth-train --name m4-outpaint-1.75 --method synthetic --pool m4-outpaint-1.75 --tag mode=outpaint --tag outpaint_scale=1.75`
  * `uv run synth-test --run m4-inpaint-single`
  * `uv run synth-test --run m4-inpaint-multi`
  * `uv run synth-test --run m4-outpaint-1.75`
* **Contact sheets:**
  * Inpainting: `evidence/m4-inpaint-single-contact.jpg`, `evidence/m4-inpaint-multi-contact.jpg`
  * Outpainting: `evidence/m4-outpaint-1.25-contact.jpg`, `evidence/m4-outpaint-1.75-contact.jpg`
  * *Observations:* Inpainted images retain 100% of the true cat's pixels, avoiding anatomical hallucinations. However, outpainted images at 1.75 shrink the cat significantly into the scene center, sometimes adding frame/border artifacts.
* **Results on validation:**

| Run | Egyptian Mau Recall (mean ± std) | Macro-F1 (mean ± std) |
|---|---|---|
| m4-inpaint-single | 0.7000 ± 0.0500 | 0.8781 ± 0.0098 |
| m4-inpaint-multi | 0.6800 ± 0.0570 | 0.8751 ± 0.0111 |
| m4-outpaint-1.25 | 0.6400 ± 0.0418 | 0.8776 ± 0.0139 |
| m4-outpaint-1.75 | 0.6600 ± 0.0652 | 0.8878 ± 0.0146 |

![Meeting 4 Validation Plot](evidence/m4_comparison.png)

* **What I see (Shortcut Learning & Backgrounds):**
  * **Shortcut Learning:** While `m4-inpaint-single` slightly edged out `m4-inpaint-multi` on validation (0.7000 vs 0.6800), on unseen test data `m4-inpaint-multi` clearly won (**0.7467 vs 0.7267**). When all synthetic samples share a single environment, the network partially relies on background features (shortcuts) rather than invariant feline features, leading to poorer generalisation.
  * **Do new backgrounds help as much as new cats?** No. While inpainting improved over classical augmentations (0.7467 vs 0.6733), it remained below pure generative modeling (`m2-base` 0.7600). The classifier benefits more from new cat poses, body shapes, and angles than from varied surroundings around the same 15 cats.
  * **Outpainting failure:** Outpainting performed poorly on test data (0.6000 recall). Shrinking the cat reduced the effective resolution of the spotted coat pattern, hurting discrimination against striped Bengals.
* **Test results:**

| Run / Method | Test Mau Recall (mean ± std) | Test Macro-F1 (mean ± std) |
|---|---|---|
| m4-inpaint-single | 0.7267 ± 0.0435 | 0.8790 ± 0.0071 |
| **m4-inpaint-multi** | **0.7467 ± 0.0447** | **0.8769 ± 0.0151** |
| m4-outpaint-1.75 | 0.6000 ± 0.0408 | 0.8680 ± 0.0092 |

## Meeting 5 — Final comparison and presentations
* **Overview:** Comprehensive comparison across all meetings.
