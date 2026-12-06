# BlitzID Model & Technique Audit

**Date:** 2026-12-06
**Scope:** CPU inference stack, model choices, document processing, and release readiness
**Status:** Internal release audit; not part of the shipped Python package
**Post-audit update (2026-12-06):** DocAligner LC100 was implemented as the default document-crop fallback after this audit, the review findings were fixed, and the current benchmark/accuracy summary is in section 3.1. See sections 5 and 6.1.

---

## 1. Executive summary

**The current stack is release-ready.** YuNet, SFace, RapidOCR PP-OCRv6 small, MiniFASNetV2, FairFace, zxing-cpp, and the custom ICAO 9303 MRZ parser are all defensible choices for a commercial CPU deployment. I found no better commercial-safe replacement for any of them.

There is one confirmed quality gap: **classical document corner detection fails on two of the five real document fixtures** (`nys_driver_license_sample.webp` and `tlc_driver_license_sample.png` return no quad). A 4.7 MB Apache-2.0 model, **DocAligner LC100**, fixes both and found the document in 16/16 valid single-card synthetic cases versus 15/16 for the classical detector. It is now wired in as the **default fallback when the classical detector finds no plausible quad**.

**Recommendation:**

- **If the client only uses `/api/analyze` (OCR, MRZ, barcode, face, attributes, anti-spoof): ship now.** No face-model changes are needed.
- **If the client relies on `/api/crop` for driver's licenses or arbitrary captures: the DocAligner fallback is enabled by default.** Verify it on the client's hardware and representative US captures before locking an SLA.
- **Do not** switch to EdgeFace, SCRFD, ArcFace, or InsightFace models for the commercial US release. They are more accurate on paper, but their weights are non-commercial and cannot be shipped to a paying client without a written license.

This is a licensing conclusion, not an absolute quality claim. If the client obtains written commercial licenses for those weights, re-run the face-model bake-off on the client's data before deciding; a marginal accuracy gain does not justify a migration before launch.

---

## US-first launch note

The first release targets the United States. That shifts the acceptance priorities, but not the model choices:

- **US driver's licenses and state IDs** are ID-1 cards and typically carry an AAMVA PDF417 barcode on the back. The parser already supports AAMVA versions 02–14; verify coverage against the states the client expects. The committed `nys_driver_license_sample.webp` and `tlc_driver_license_sample.png` fixtures are now the primary crop acceptance cases, and DocAligner fixes both.
- **US passports** use the TD3 MRZ, already supported. Use the MRZ/barcode as the source of truth for identity fields; printed text and LLM extraction are secondary evidence.
- **Vertical under-21 IDs** are accepted: document QC matches ID-1/ID-3 aspect ratios in either orientation, with a tighter 5%/8% portrait pass/warn band so spaced front/back composites are rejected. The crop is returned in the captured orientation, not silently rotated.
- **Age-gated use cases** (21+ alcohol, 18+ tobacco, etc.) should read date of birth from the MRZ or AAMVA barcode, not from an LLM guess. The client decides the policy; we provide the extraction confidence and source.
- **Biometric privacy is a client decision, not a model restriction.** If the client collects face images or face-derived attributes in Illinois, Texas, Washington, California, or other states, BIPA/CUBI/HB 1493/CCPA-CPRA disclosure, consent, retention, and service-provider terms may apply. We keep the attribute data available and give the client the measurements; legal review and policy belong to the client.
- **Model licenses remain our constraint.** FairFace is CC BY 4.0 (attribution required); YuNet is MIT; SFace, MiniFASNet, PP-OCR, and DocAligner are Apache 2.0. All are compatible with a commercial US release. EdgeFace and InsightFace weights are not, unless the client obtains a commercial license.

---

## 2. What was checked

Each component was evaluated for three things:

1. **Quality** — published benchmarks where available, plus local fixtures and targeted tests.
2. **Speed** — measured latency on the project benchmark host.
3. **License** — whether the model weights can legally ship in a commercial product.

The audit covered:

- Face detection: YuNet 2026may vs 2023mar, int8, int8 block-quantized, and OpenCV DNN engine variants.
- Face recognition: SFace FP32 vs int8 vs int8 block-quantized, plus a 1,000-pair LFW stress test.
- OCR: PP-OCRv6 tiny, small, and medium; thread counts; classifier on/off; mixed detection/recognition tiers.
- Document crop: classical OpenCV pipeline vs DocAligner LC100 on real fixtures and 24 synthetic perspective cases.
- Anti-spoof: MiniFASNetV2 2.7 vs the 4.0 V1SE ensemble.
- Attributes: FairFace vs MiVOLO.
- Barcode and MRZ: technique and library review.
- Release health: tests, lint, type checking, dependency audit, and security scan.

---

## 3. Test environment

| Item | Value |
|---|---|
| CPU | AMD Ryzen Threadripper PRO 5975WX (32 cores / 64 threads) |
| Python | 3.12.16 |
| OpenCV | 5.1.0 |
| onnxruntime | 1.32.0 |
| OS | Linux x86_64 |
| Project venv | `.venv`, managed by `uv` |
| Dev extras | Installed with `uv sync --extra dev` |
| Model cache | `/tmp/blitzid-models` |

Absolute timings on this machine are optimistic. They are useful for comparing alternatives, not for predicting client latency. The final acceptance test should be repeated on the client's 2–8 vCPU deployment.

Test data:

- The five committed document fixtures in `images/`.
- The 1927 Solvay Conference photo (29 people) for multi-face detection.
- LFW `pairsDevTest`: 500 genuine pairs and 500 impostor pairs, 1,549 unique images.
- 24 synthetic perspective cases built from the document fixtures, with known ground-truth corners.
- The eight upstream MiniFASNet sample images (six fake, two real).
- Random noise, blank images, and the license-plate artwork as negative controls.

---

## 3.1 Current benchmark summary

All timings are medians in milliseconds on the audit host. Standard rows come from `scripts/benchmark.py --runs 5`; the TLC crop row and the attribute, anti-spoof, and barcode rows are separate 10- or 30-run medians from the same models and fixtures. "Init" includes the first model load (or the first call for the crop fallback); "median" is the steady-state call.

### Speed

| Component | Configuration | Init (ms) | Median (ms) | Fixture / notes |
|---|---|---:|---:|---|
| YuNet | fast preset | 2.6 | **8.8** | German ID card |
| YuNet | balanced preset | 2.4 | **12.4** | German ID card |
| YuNet | accurate preset | 2.4 | 11.6 | German ID card |
| YuNet | balanced, cache hit | 0.0 | 3.3 | same image again |
| SFace | `FaceVerifier.verify`, same image twice | 35.7 | **27.8** | includes two detections |
| SFace | embedding only | — | **3.3** | aligned 112×112 crop |
| FairFace | full `read` (detect + attributes) | — | **17.6** | German ID card, one face |
| FairFace | model only (`read_faces`) | — | **9.2** | same detected face |
| MiniFASNetV2 | full `read` (detect + score) | — | **13.3** | German ID card, one face |
| MiniFASNetV2 | model only (`read_faces`) | — | **4.4** | same detected face |
| RapidOCR | small, TD1 fixture | 771.4 | **563.7** | `scripts/benchmark.py` |
| RapidOCR | small, TD3 fixture | — | 405.3 | tier test |
| RapidOCR | medium, TD1 fixture | — | 1,410.9 | tier test |
| RapidOCR | tiny, TD1 fixture | — | 447.5 | tier test |
| MRZ | `MRZReader.read` (includes OCR) | 575.8 | **545.8** | TD1 fixture |
| Barcode | zxing-cpp PDF417 decode | — | **1.55** | synthetic AAMVA v08 |
| DocumentCropper | classical fast path | 27.9 | **26.9** | German ID card |
| DocumentCropper | fallback path | 155.0 | **125.9** | NYS license; 980×642 |
| DocumentCropper | fallback path | — | **41.1** | TLC license; 800×533 |

### Accuracy and quality

| Component | Metric | Result | Notes |
|---|---|---|---|
| YuNet | official WIDER FACE AP | **0.8844 / 0.8656 / 0.7503** | easy / medium / hard |
| YuNet | multi-face fixture | 31 boxes at confidence 0.5 | Solvay photo has 29 people; slight over-detection |
| YuNet | LFW detection coverage | **0 failures / 1,549 images** | full SFace pipeline run |
| SFace | official LFW accuracy | **99.40%** | OpenCV Zoo model card |
| SFace | local LFW pipeline accuracy | **96.0%** at threshold 0.363 | 500 genuine + 500 impostor pairs |
| SFace | best local operating point | 96.1% at threshold 0.352 | no meaningful gain over default |
| SFace | impostor separation | mean 0.093, p95 0.246 | threshold 0.363 is conservative |
| SFace | cross-fixture impostors | max 0.232 | all below threshold |
| SFace int8 | local LFW accuracy / speed | 95.6% / 11.8 ms | slower and weaker; not used |
| FairFace | official age / gender accuracy | **59.70% / 94.20%** | FairFace benchmark; advisory metadata |
| MiniFASNetV2 | upstream sample set | **7/8** | one screen-replay sample missed; challenge-response remains the gate |
| RapidOCR small | MRZ parse success | **2/2** | TD1 and TD3 check digits pass |
| RapidOCR medium | MRZ parse success | **2/2** | TD1 and TD3 check digits pass |
| RapidOCR tiny | MRZ parse success | **1/2** | TD1 check digit failed in the full tiny configuration |
| Barcode | AAMVA edition coverage | 02–14 covered by tests | synthetic payloads, no PII |
| Crop, classical | real fixtures with a quad | 3/5 | NYS and TLC returned no quad |
| Crop, classical | valid single-card synthetic | **15/16** | mean corner error 0.37% of diagonal on found cases |
| Crop, classical + DocAligner | real fixtures with a quad | **5/5** | NYS/TLC fixed; bub/td3/nl_td1 unchanged |
| Crop, DocAligner fallback | valid single-card synthetic | **16/16** | mean corner error 0.33% of diagonal |
| Crop QC | portrait ID-1/ID-3 aspect | **pass** at 5%; warn at 8% | vertical US under-21 IDs pass; spaced front/back composites fail |
| Crop, DocAligner fallback | negative controls | no corners on noise, blank, Solvay | license-plate square lands in aspect **warn**, not fail |

### OCR tier and thread measurements

TD1 and TD3 MRZ fixtures:

| Tier | TD1 (ms) | TD3 (ms) | TD1 MRZ | TD3 MRZ | Printed text |
|---|---:|---:|---|---|---|
| tiny | 447.5 | 226.9 | fail | pass | misreads `KONINKRJK`, `1D123456 789` |
| **small (default)** | **555.8** | **405.3** | **pass** | **pass** | occasional `NETHEALANDS`, `MorganMotorist` |
| medium | 1,410.9 | 1,057.6 | pass | pass | correct `KINGDOM OF THE NETHERLANDS`, `Morgan Motorist` |

OCR thread scaling on the TD1 fixture (same host):

| Threads | Median (ms) |
|---|---:|
| 1 | 1,998 |
| 2 | 1,360 |
| 4 | 837 |
| 8 | **467** |
| default (all 64) | 555 |

On a client-class 4–8 vCPU host the default already matches the core count; the 8-thread cap only matters on large multi-core servers. OCR remains the dominant per-document cost.

### How to read these numbers

- The **face path is cheap**: detection, attributes, anti-spoof, and verification are all tens of milliseconds or less on this host. It is not the throughput bottleneck.
- **OCR is the bottleneck**: roughly 0.4–0.6 s for the small model on these fixtures, and 1.0–1.4 s for the medium quality tier. On a 4–8 vCPU client host, expect roughly 2–4× these latencies.
- **Cropping is fast on the common case** (~27 ms) and pays ~41–126 ms only when the classical detector fails and DocAligner runs. That is acceptable for a synchronous `/api/crop` endpoint; it would be more noticeable inside a high-volume batch path.
- **Accuracy caveats:** the local LFW 96.0% is a full-pipeline stress test (YuNet detection + alignment), not the official 99.4% evaluation. The crop accuracy is measured on committed specimens and synthetic perspectives, not on real client captures. The anti-spoof sample set is eight images. Treat these as directional evidence and re-run the pilot on client data.
- **End-to-end `/api/analyze` was not benchmarked** here; the numbers are component costs. Queue, Redis, and API overhead are additional and depend on deployment.

---

## 4. Findings by component

### 4.1 Face detection — keep YuNet 2026may FP32

**Current choice:** `face_detection_yunet_2026may.onnx`, FP32, dynamic input, via OpenCV DNN.

**Official quality:** WIDER FACE validation AP is **0.8844 easy / 0.8656 medium / 0.7503 hard**.

**Local speed:**

| Pipeline | Fixture | Init | Median |
|---|---|---:|---:|
| fast | German ID card | 2.5 ms | **8.8 ms** |
| balanced | German ID card | 2.4 ms | **12.4 ms** |
| accurate | German ID card | 2.4 ms | 11.6 ms |
| balanced cache hit | same image again | 0.0 ms | 3.3 ms |

**Alternative tests:**

- **YuNet 2023mar FP32:** slower than 2026may at 480×480 and 640×640.
- **YuNet int8:** slower, not faster. OpenCV does not exploit this quantization path efficiently.
- **YuNet int8 block-quantized:** same speed as FP32 at 640, but produced more boxes on the Solvay photo (33 vs 31 at 480), with no accuracy benefit.
- **OpenCV ONNX Runtime engine (`OPENCV_FORCE_DNN_ENGINE=4`):** no consistent gain over the default engine.
- **320×320 input:** detects zero faces on the 29-person Solvay photo because the faces are small. 480×480 and 640×640 are the right operating points. This is expected and documented by the project's presets.

On the Solvay photo, the detector produced 31 boxes at confidence 0.5 against 29 people. That is slight over-detection, not a document-scale problem. ID portraits are large and centered; this is not a risk for the primary use case.

**Why not SCRFD or RetinaFace?** SCRFD 500M is more accurate on WIDER hard (~0.83 vs 0.75), but InsightFace explicitly states that its models and training data are for **non-commercial research only**. That rules it out for a paid client. The permissive alternatives do not beat YuNet on CPU.

**Recommendation:** keep YuNet 2026may FP32 and the existing presets unchanged.

---

### 4.2 Face recognition — keep SFace FP32 and threshold 0.363

**Current choice:** `face_recognition_sface_2021dec.onnx`, FP32, 128-dimensional embeddings, cosine similarity, threshold 0.363.

**Official quality:** OpenCV Zoo reports **99.40% LFW accuracy**.

**Local full-pipeline LFW stress test:** faces were detected with YuNet, aligned with the project's SFace template, and compared across 500 genuine and 500 impostor pairs:

| Metric | SFace FP32 | SFace int8 |
|---|---:|---:|
| Accuracy at threshold 0.363 | **96.0%** | 95.6% |
| Best accuracy | 96.1% at 0.352 | 95.9% at 0.322 |
| Genuine mean score | 0.647 | 0.633 |
| Impostor mean score | 0.093 | 0.093 |
| Genuine 5th percentile | 0.119 | 0.117 |
| Impostor 95th percentile | 0.246 | 0.250 |
| Detection failures | **0 / 1,549** | 0 / 1,549 |
| Embedding latency | **3.3 ms** | 11.8 ms |

The absolute 96% is lower than the official 99.4% because this test uses the full detection-and-alignment pipeline rather than the official evaluation protocol. It is still a useful relative comparison, and it shows that the default threshold is conservative: the impostor 95th percentile is 0.246, well below 0.363.

On the committed document fixtures, all cross-identity pairs scored at most 0.232, comfortably below the threshold. The same image compared with itself scores 1.0.

**Alternative tests:**

- **SFace int8:** 3.5× slower and slightly less accurate on this CPU. Reject.
- **SFace int8 block-quantized:** OpenCV DNN cannot run it. Reject.
- **EdgeFace XXS/XS/S:** smaller and more accurate on paper (LFW 99.57–99.78%), but the Idiap weights are **CC BY-NC-SA 4.0**, which prohibits commercial use. Reject.
- **ArcFace / InsightFace recognition models:** non-commercial weights. Reject.

**Recommendation:** keep SFace FP32 and the 0.363 threshold. Do not lower the threshold to chase 0.1 percentage points on LFW; the extra false-accept risk is not worth it.

---

### 4.3 OCR — keep PP-OCRv6 small as the default

**Current choice:** RapidOCR 3.10.0 with PP-OCRv6 **small** detection and recognition models, PP-OCRv4 mobile classifier, onnxruntime CPU.

Measured on the TD1 and TD3 MRZ fixtures:

| Tier | TD1 latency | TD1 MRZ | TD3 latency | TD3 MRZ |
|---|---:|---|---:|---|
| tiny | 447.5 ms | **failed check digit** | 226.9 ms | parsed |
| **small (current)** | **555.8 ms** | **parsed** | **405.3 ms** | **parsed** |
| medium | 1,410.9 ms | parsed | 1,057.6 ms | parsed |

Text-quality observations:

- **Small** reads the MRZ correctly but occasionally mangles printed text: `KINGDOM OF THE NETHEALANDS`, `MorganMotorist` without the space.
- **Medium** fixes those printed-text errors (`KINGDOM OF THE NETHERLANDS`, `Morgan Motorist`) but costs about 2.5× the latency.
- **Tiny** is about 1.6× faster than small but misreads printed fields (`KONINKRJK`, `1D123456 789`) and failed the TD1 MRZ when used for both detection and recognition.

Tuning experiments:

- OCR thread scaling on this host: 1 thread 1,998 ms, 2 threads 1,360 ms, 4 threads 837 ms, 8 threads **467 ms**, default (all cores) 555 ms. Eight threads was the best point on this 64-thread machine. On a 4–8 vCPU server the default is already appropriate.
- Disabling the text classifier saved little and was inconsistent.
- Lowering `max_side_len` did not help because the fixture images are small.
- `det=small + rec=tiny` is about 1.6× faster and still parsed both MRZ fixtures, but printed-text quality was noticeably worse.

**Recommendation:** keep **small** as the default. Optionally expose **medium** as an explicit `quality` mode for batch extraction or difficult documents, and **det=small + rec=tiny** as a `fast` mode only if printed-text fidelity is not required. Do not change the default before release.

---

### 4.4 Document crop — the one meaningful quality gap

**Current choice:** classical OpenCV pipeline: Canny edges, contour approximation, largest plausible quad with edge support, perspective warp, then quality checks.

Results on the five real fixtures:

| Fixture | Classical result | Assessment |
|---|---|---|
| `bub_der_personalausweis_kopie.jpg` | full card, verdict warn | correct |
| `td3_passport_specimen.jpg` | full page, verdict reject | correct; rejection is due to the black margins/brightness check |
| `nl_td1_id_specimen.jpg` | top card of the front+back composite | correct for a single card |
| `nys_driver_license_sample.webp` | **no quad found** | false reject |
| `tlc_driver_license_sample.png` | **no quad found** | false reject |

Synthetic perspective benchmark: the real document images were warped onto textured backgrounds with rotation, perspective, blur, and noise, and predicted corners were compared to the known ground truth. Of the 16 valid single-card cases (TD3 passport and NYS license), the classical detector found **15/16**. Its corner error on successful cases was about **0.37% of the image diagonal** mean and **0.11%** median.

**DocAligner LC100**, an Apache-2.0 document corner model, was then tested:

| Metric | Classical | DocAligner LC100 |
|---|---:|---:|
| Valid single-card synthetic cases found | 15/16 | **16/16** |
| Real `nys` fixture | no quad | **correct** |
| Real `tlc` fixture | no quad | **correct** |
| Real `bub` fixture | correct | **only 3 corners** |
| Corner error, valid cases | ~0.37% mean | ~0.33% mean |
| Latency | ~27 ms | ~35–44 ms steady state |
| Model size | 0 | 4.7 MB |
| License | n/a | **Apache 2.0** |

Important behavioral details:

- On the `nl_td1` composite image, DocAligner returns a quad around both the front and back. The project's ID-aspect gate rejects that, so the classical top-card crop is retained. This is the desired behavior for a single-card API.
- On the German ID fixture, DocAligner returns only three corners, so the classical result must be kept.
- On the license-plate artwork, DocAligner produces a square quad, which lands in the aspect-ratio **warn** band rather than fail. The classical path also finds the plate and returns a warn-level result. If the client needs non-document rejection, that needs a content classifier or a tighter policy; the crop model alone does not provide it.
- On random noise, blank images, and the Solvay photo, DocAligner produces no corners.

**Implemented integration:** the classical detector runs first. If it returns a plausible quad, that result is kept; otherwise DocAligner runs, and a four-corner result is accepted when it is convex and its quad passes the aspect gate. This preserves the classical fast path (~27 ms on the fixtures), fixes both driver-license false rejects, and does not change behavior for the files that already work. The benchmark on this host measured 155.0 ms for the first NYS fallback (including lazy model load), 125.9 ms median on the 980×642 NYS fixture, and ~41 ms on the smaller TLC fixture.

**Model facts:**

- Project file: `docaligner_lcnet100.onnx` (upstream `docaligner-lcnet100.onnx`)
- Source: DocsaidLab DocAligner, mirrored at `https://huggingface.co/kittypdf/DocAligner-ONNX`
- Size: 4,767,987 bytes
- SHA-256: `f4117b786e3a18470f3865c93f3c2bd69d9b998edd60f385574a5c665e79594e`
- License: Apache 2.0
- Input: BGR, 256×256, CHW, scaled to [0, 1]
- Output: four heatmaps; threshold at 0.3, take the largest connected component per channel, use its centroid

---

### 4.5 Anti-spoof — keep the single MiniFASNetV2 2.7 model

The current 2.7_80x80 MiniFASNetV2 was compared against the upstream 4.0_80x80 MiniFASNetV1SE and the two-model ensemble on the eight upstream sample images:

| Configuration | Correct classifications |
|---|---:|
| 2.7 model alone | **7/8** |
| 4.0 model alone | 7/8 |
| Ensemble average | 7/8 |

Both models misclassified the same screen-replay sample as real with near-certainty. Adding the second model doubles inference cost with no measured benefit.

**Recommendation:** keep the single 2.7 model. Continue to treat it as advisory and keep the challenge-response liveness flow as the actual gate. A larger anti-spoof evaluation would require a proper dataset; the eight-image sample is only a smoke test.

---

### 4.6 Attributes — keep FairFace

FairFace is licensed CC BY 4.0 and is adequate for advisory age, gender, and race attributes. MiVOLO is slightly better on age and gender on FairFace (61.07% age, 95.73% gender versus 59.70% and 94.20%), but:

- It does not provide race.
- It adds another model and dependency surface.
- Its licensing is ambiguous: the repository says Apache 2.0, while its `setup.py` header reportedly says CC BY-SA 4.0.

**Recommendation:** keep FairFace. Revisit only if age/gender quality becomes a product requirement and the license ambiguity is resolved.

---

### 4.7 Barcode and MRZ — no changes

- **Barcode:** `zxing-cpp` 3.2.1 is the strongest CPU PDF417 decoder available and is already used. Competing decoders are either commercial, slower, or weaker on PDF417. No action.
- **MRZ:** the custom parser implements ICAO 9303 TD1/TD2/TD3 with check-digit validation and field-specific alphabets. It is more reliable than generic MRZ libraries because it refuses to guess. No action.

---

### 4.8 Structured extraction and API

Structured extraction uses `pydantic-ai` against any OpenAI-compatible endpoint. No live-LLM benchmark was run because that requires endpoint credentials and a representative document set. The design is correct: OCR text is untrusted input, output is schema-validated, and the LLM is optional.

Operational note: OCR is serialized behind a per-engine lock and the default worker concurrency is 2. On a client-class 4–8 vCPU host, expect roughly 1–2 OCR-dependent jobs per second per API replica. If throughput matters, scale replicas rather than increasing in-process concurrency. Re-benchmark on the client's hardware before committing to SLA numbers.

---

## 5. Recommendations and implementation steps

### Priority 0 — Release blockers

**None for the core analyze pipeline.** The models are commercially licensed, tests pass, and security scans are clean.

**Conditional remaining item:** if `/api/crop` is part of the client's acceptance criteria for driver's licenses, complete the client-hardware acceptance test for the DocAligner fallback before handoff. The implementation itself is in place and enabled by default.

---

### Priority 1 — DocAligner LC100 document-crop fallback (implemented)

**Implementation status:** implemented in `src/blitzid/reading/_docaligner.py` and `DocumentCropper`; enabled by default with a classical fast path and a gated fallback. The remaining work is acceptance testing on the client's hardware and US capture set.

**Estimated effort:** half a day to one day, including tests and docs.
**Expected benefit:** fixes both real driver-license false rejects, with no change to the fast path.
**Risk:** low; the model is Apache 2.0, small, and only invoked when the classical detector fails.

**Implementation checklist:**

- [x] Add a model constant and `ModelManager` entry for:
  - Filename: `docaligner_lcnet100.onnx`
  - URL: `https://huggingface.co/kittypdf/DocAligner-ONNX/resolve/main/docaligner-lcnet100.onnx`
  - SHA-256: `f4117b786e3a18470f3865c93f3c2bd69d9b998edd60f385574a5c665e79594e`
- [x] Add the model to `scripts/download_models.py` so Docker bakes it into the image.
- [x] Add `reading/_docaligner.py`:
  - Preprocess: `cv2.resize(img, (256, 256))`, CHW float32, divide by 255.
  - Run the ONNX session.
  - For each of the four heatmap channels: resize to the original image size, threshold at 0.3, find the largest connected component, and use its centroid.
  - Return four corner points, or `None` if any channel is empty.
- [x] Modify `DocumentCropper`:
  - Added `deep_fallback=True`, `model_dir`, `allow_downloads`, and an injectable corner-detector parameter.
  - Classical detector runs first; if it returns a plausible quad, the deep model is not loaded.
  - If the classical detector returns no quad (or an aspect-ratio fail), DocAligner loads lazily.
  - The deep quad is accepted only when it has four corners, enough area, and a warped crop that is not an aspect-ratio fail.
  - Missing weights raise `ModelError`; they are not silently treated as “no document.”
- [x] Add tests:
  - Classical success → deep model is not called.
  - Classical failure + four plausible deep corners → crop returned, `document_found` passes.
  - Fewer than four deep corners → no document.
  - Implausible deep aspect → rejected.
  - Missing weights → `ModelError`.
  - Real NYS fixture → cropped through the fallback.
- [x] Update:
  - `README.md` document-crop description and API reference.
  - `CHANGELOG.md` under `[Unreleased]`.
  - `THIRD_PARTY_NOTICES.md` with DocsaidLab attribution and Apache 2.0.
  - `models/README.md` with the new model and digest.
  - `docs/coding-standard.md` with the explicit, fail-closed document-crop fallback contract.
- [x] Verify locally:
  - NYS fixture now returns a four-corner crop with `document_found=pass`; median 125.9 ms in the benchmark (980×642 image, including the classical pass).
  - TLC fixture returns a four-corner crop; ~41 ms on this host.
  - `bub`, `td3`, and `nl_td1` behavior is unchanged.
  - Successful classical crops stay on the ~27 ms fast path.
  - Model download from the pinned URL matches the SHA-256 digest.
- [ ] Re-run the crop acceptance benchmark on the client's hardware and representative US state-ID captures. Target: no regression on classical success, and a p95 fallback cost the client accepts.

---

### Priority 2 — Optional OCR quality mode

Only if the client needs better printed-text extraction (for example, for LLM structured extraction or human review):

- Add an opt-in `quality` tier using PP-OCRv6 **medium** for detection and recognition.
- Keep **small** as the default.
- Measure the throughput impact on the client's hardware first; expect roughly 2.5× OCR latency.
- Do not switch the default without a representative document set showing that the quality gain matters in production.

---

### Priority 3 — Client pilot and calibration

Before locking an SLA:

1. Collect 100–500 representative client captures (with proper consent and retention rules).
2. Measure per-document:
   - Crop success rate and verdict distribution.
   - OCR/MRZ success rate.
   - Face detection and verification results.
   - End-to-end latency at the client's concurrency.
3. Re-check the SFace threshold and the document QC thresholds against that sample. The current values are conservative and should be validated, not assumed.
4. Re-run the anti-spoof evaluation on a larger, representative attack set if anti-spoof is a contractual requirement.

US-first additions:

5. Obtain specimen or consented captures for each target state ID and verify the AAMVA barcode version and PDF417 decode rate.
6. Include vertical under-21 IDs and non-driver state IDs; confirm the crop and aspect checks do not false-reject them.
7. Include US TD3 passports; confirm DOB and document number come from MRZ/barcode and are cross-checked against printed text.
8. Have the client complete its biometric-data legal review (BIPA, CUBI, HB 1493, CCPA/CPRA as applicable). We provide the measured data and confidence; the client decides retention, consent, and use.

---

### Face-model switch decision matrix

This is a licensing decision first and a quality decision second. The confidence is high on the license constraint; it is not an absolute claim that these are the best models in existence.

| Candidate | Potential gain | Weight license | Release decision |
|---|---|---|---|
| SCRFD 500M | Better small/occluded-face detection (WIDER hard ~0.83 vs YuNet 0.75) | InsightFace: non-commercial research only | Do not ship without a written commercial license |
| ArcFace MobileFaceNet | Potentially stronger hard-pair recognition than SFace | InsightFace: non-commercial research only | Do not ship without a written commercial license |
| EdgeFace XXS/XS/S | Smaller, higher LFW/IJB-C than SFace on paper | Idiap weights: CC BY-NC-SA 4.0 | Do not ship without a written commercial license |
| SFace FP32 | 99.40% official LFW; 3.3 ms embedding locally | Apache 2.0 | **Ship** |
| YuNet 2026may | 0.8844 / 0.8656 / 0.7503 WIDER AP; 8.8–12.4 ms locally | MIT | **Ship** |

If the client obtains commercial licenses in writing, run a bake-off on the same LFW protocol, a US ID/selfie pilot, and the client's CPU. Switch only for a material gain at a fixed false-accept rate, or a material speed/size gain at equal accuracy. Marginal gains do not justify the migration and re-validation cost before launch.

---

### Do not do

- **Do not adopt EdgeFace, SCRFD, ArcFace, or InsightFace weights.** Their published accuracy is higher, but the weights are non-commercial. The license risk is not worth the gain.
- **Do not replace SFace with int8.** It is slower on this CPU and slightly less accurate.
- **Do not replace YuNet with int8 or the 2023 model.** No measured gain.
- **Do not add the second MiniFASNet model.** It did not improve the sample-set result and doubles cost.
- **Do not use PP-OCRv6 tiny as the default.** It is faster but misreads printed text and failed a TD1 MRZ check digit in one configuration.
- **Do not use DocAligner as the sole cropper.** It returns only three corners on the German ID fixture and returns the full composite on the stacked Dutch fixture; a classical fast path plus a gated fallback is the correct design.

---

## 6. Release health checks

Run against the current worktree:

| Check | Result |
|---|---|
| `uv run pytest -q` | **615 passed, 3 skipped** |
| `uv run ruff check src/ tests/ scripts/` | clean |
| `uv run ruff format --check src/ tests/ scripts/` | 64 files already formatted |
| `uv run mypy src/ scripts/` | clean, 42 source files |
| `uv run pre-commit run --all-files` | all hooks passed |
| `uvx radon cc src scripts tests -s` | no C–F complexity blocks |
| `uvx vulture src/ tests/ scripts/ --min-confidence 60` | no new dead code; remaining hits are pre-existing framework/test patterns |
| `uv run --with pip-audit pip-audit` | no known vulnerabilities |
| `uvx bandit -r src scripts` | 0 medium/high; 61 low `B101` asserts in `scripts/` (expected) |

Post-implementation benchmark (`scripts/benchmark.py --runs 5`):

| Pipeline | Benchmark | Init (ms) | Median (ms) |
|---|---|---:|---:|
| DocumentCropper | crop (German ID, classical fast path) | 27.9 | 26.9 |
| DocumentCropper | crop (NYS driver license, deep fallback) | 155.0 | 125.9 |
| YuNet balanced | detect_face (German ID) | 2.4 | 12.4 |
| SFace | verify (same image twice) | 35.7 | 27.8 |
| RapidOCR | read (TD1 fixture) | 771.4 | 563.7 |
| MRZ | read (TD1 fixture) | 575.8 | 545.8 |

Repository state after the implementation: `uv.lock` from the requested package upgrade; new `src/blitzid/reading/_docaligner.py` and `tests/test_docaligner.py`; modified `src/blitzid/reading/document.py`, `src/blitzid/api/_app.py`, `scripts/download_models.py`, `scripts/benchmark.py`, `tests/test_document.py`, `tests/test_api.py`, `README.md`, `CHANGELOG.md`, `docs/coding-standard.md`, `docs/integration.md`, `.env.example`, `docker-compose.yml`, `Dockerfile`, `models/README.md`, `THIRD_PARTY_NOTICES.md`, and this report.

---

## 6.1 Post-review fixes

The review of the uncommitted changes found seven issues (four warnings, three suggestions). All were addressed:

| Review issue | Fix | Verification |
|---|---|---|
| Full-resolution heatmap postprocessing at the 10000×10000 bound | Bounded processing at 1024 px on the long side, pixel-center coordinate mapping, and early return on the first empty corner channel | `test_points_scale_to_large_image_coordinates`; fallback timings unchanged on fixtures |
| Portrait aspect band admits spaced composites; warn band orientation-dependent | Portrait pass/warn bands tightened to 5%/8%; landscape keeps 15%/35%; documented rationale | `test_portrait_aspect_warns_near_the_pass_band`, `test_spaced_composite_aspect_fails` |
| Deep quads not checked for convexity | `cv2.isContourConvex` before area/aspect/warp | `test_deep_concave_quad_is_rejected`, `test_deep_duplicate_corners_are_rejected` |
| Missing DocAligner weights become unhandled 500; lazy request-path download; stale `/models` volume | API defaults `BLITZID_API_CROP_ALLOW_DOWNLOADS=0`, maps `ModelError` to `503`, logs a startup warning when weights are missing, and documents `--models-dir /models` refresh | `test_crop_model_unavailable_returns_503`; env/model docs updated |
| Full-resolution warp before aspect check; double warp on classical-aspect-fail → deep success | Aspect checked from quad side lengths before warping; only the accepted quad is warped once | `test_classical_aspect_failure_uses_deep_quad`; crop latency unchanged or lower |
| Missing tests for fallback trigger, deep gates, and largest-component selection | Added classical-aspect-fail, uniform-skip, duplicate, concave, sub-area, portrait-warn, spaced-composite, `deep_available`, scaled-coordinate, and largest-component tests | **615 passed, 3 skipped** |
| README `/api/crop` docs conflicted with the new fallback | `/api/crop` now documents DocAligner, its latency range, and `503`; performance table includes both crop paths; env docs include the new switch | README/integration/`.env.example` updated |

The full gate was re-run after the fixes: **615 passed, 3 skipped**, ruff clean, format clean, mypy clean on 42 source files, pre-commit passed, radon no C–F, no new vulture findings, pip-audit clean, and bandit with 0 medium/high findings.

---

## 7. Caveats

- **Absolute timings are host-specific.** The benchmark host has 32 cores and 64 threads. Client hardware will be slower. Use the relative comparisons to choose models, then re-benchmark on the deployment target.
- **The LFW number is a pipeline stress test, not an official benchmark.** It uses YuNet detection and the project's alignment, so 96.0% is not directly comparable to OpenCV's official 99.4%. It is useful for comparing the FP32 and int8 variants and for validating the threshold margin.
- **Synthetic perspective cases are not a substitute for real captures.** They exercise rotation, perspective, clutter, blur, and noise, but a client pilot is still required.
- **The anti-spoof sample set is tiny.** Seven of eight correct is a smoke-test result, not a security guarantee. Challenge-response liveness remains the primary gate.
- **DocAligner was tested with the LC100 model only.** The FastViT-SA24 variant is 83 MB and was not benchmarked; it is unlikely to be worth the deployment cost.
- **Structured extraction was not benchmarked end-to-end.** It depends on the client's LLM endpoint and cannot be evaluated without credentials and representative documents.

---

## 8. Bottom line

Ship the current model stack. It is fast, commercially licensed, and validated on the project fixtures. The DocAligner LC100 fallback is implemented and enabled by default for document cropping; it fixes the two confirmed US driver-license false rejects and leaves the existing fast path untouched. For the US-first release, the remaining work is a client-hardware benchmark and a representative state-ID/passport pilot, plus the client's own legal review of biometric-data handling.
