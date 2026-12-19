# Results and analysis

This file collects the results of every Phase 3 evaluation, compares them with the Phase 2 numbers, and checks them against the original objectives. It feeds the results section of the final report.

Each table names the file its numbers come from. Timings were measured on an RTX 5090 Laptop (Windows 11, CUDA 12.8) unless a table says otherwise, and will differ on other GPUs. Accuracy numbers should not.

Phase 2 numbers come from the Phase 2 report (`Team_Rocket_PokeScanner_Phase2_Report.pdf`, section 5), not from a file in this repository.

## Outcomes against the original objectives

| Objective | Target | Phase 2 status | Phase 3 outcome | Status |
|---|---|---|---|---|
| Identify the auctioned card | Correct top-1 printing | Top-1 correct on 3 of 3 photos of new-set cards | 98.2% top-1 on 500 undistorted catalog images, 46.0% to 93.0% under single synthetic distortions. Top-1 on real stream frames is not measured yet (no card identities for the test set). | Partly met |
| Fast enough for a 3-second auction | ≤ 100 ms from capture to overlay | About 0.18 s per frame, offline, reported as met | Offline recognition steps: median 57.8 ms. Live end-to-end: median 152.4 ms, p95 210.3 ms. | Not met live |
| Show price and max bid | Market price, max bid = (price − shipping) × 0.82, "no bid" below shipping | Met | Implemented in `pokescanner/pricing/bidding.py` with unit tests in `tests/test_bidding.py` (PR #16) | Met |
| Handle graded slabs | Company, label type, grade, graded price | Partly met: grade read on 98 of 116 slab frames (84%) | On 39 unseen val frames read by eye: company right on 32 of 33 supported slabs, grade right on 32 of 38 (84.2%), no grade on 6. | Partly met |
| Work on unseen streams | Metrics on frames from streams never used in training | Not measured | 321-frame test set from a held-out stream. Through the scanner, v1 found a card in 99.0% of 298 frames with one and fired on 10 of 16 frames without one. v2 found 94.6% and fired on 1. | Measured for detection only |

Sources: Phase 2 report (sections 5 and 6), `README.md` (Objectives), `results/robustness.md`, `results/replay_latency.json`, `results/latency.md`, `docs/PROGRESS.md` (2026-12-18).

Note on the speed objective: the Phase 2 report counted about 0.18 s per frame as met. That figure is already above the 100 ms target in `README.md`.

## In-distribution vs new frames

Phase 2 tested on validation frames from the same streams as training, on catalog-like photos, and offline. Phase 3 adds frames from a stream never used in training, synthetic distortions and a live run.

| Measure | Phase 2 (same streams or offline) | Phase 3 (new stream or live) | Phase 3 source |
|---|---|---|---|
| Card detector recall | 0.976 on 54 val frames from the training streams | v1 found the card in 99.0% of 298 edgerips frames with a card | `results/detection_test.md` |
| Detection on hard frames (blur, two cards, half hidden) | Not measured | v1 92.3% of 39 frames | `results/detection_test.md` |
| False triggers on frames with no auction card | Not measured on new streams (val precision 0.998) | v1 fired on 10 of 16 frames | `results/detection_test.md` |
| Recognition top-1 | 3 of 3 photos, margin over #2 as low as 0.007 | 98.2% undistorted, 46.0% for a card 50 px wide, 62.6% under σ=6 blur, 56.6% at −25° rotation | `results/robustness.md` |
| Latency | About 0.18 s per frame, offline (sum of stage medians) | 152.4 ms median end-to-end, live | `results/latency.md` |
| Slab grade | Grade read on 98 of 116 frames (84%), on the slab detector's own training frames | Grade correct on 32 of 38 unseen val frames (84.2%) | `results/slab_accuracy.md` |

What this shows:

- Detector recall held up on the new stream. v1 found 99.0% of present cards, close to the 0.976 val recall.
- False alarms are what Phase 2 could not see. On the new stream v1 fired on 10 of 16 frames with no auction card (card walls, booster packs, card backs). The val frames came from the training streams, so this did not show up there.
- Recognition is close to perfect on clean images but drops with resolution and geometry. Phase 2's 3 of 3 came with thin margins and said little about stream conditions.
- The Phase 2 speed figure was offline. Live, the same GPU also decodes and renders the stream, and detect and CLIP encode take about twice as long as in the offline replay.

The detector numbers above come from the scanner's own `CardDetector.detect()` (#9). They match the raw `YOLO.predict` numbers in `docs/PROGRESS.md` exactly, so the scanner's size filter changes none of these frame-level counts.

Ambiguity: Phase 2 reports card detector mAP50 0.975 on the 54 val frames, and `docs/PROGRESS.md` reports v1 mAP50-95 0.989 on the same 54 frames. mAP50-95 cannot exceed mAP50 in one evaluation, so these come from different runs or settings. Re-measured on one code path (#9, below) on the GPU, v1 gets mAP50 0.995 and mAP50-95 0.989 on these frames, which matches `docs/PROGRESS.md`. The Phase 2 mAP50 of 0.975 came from an earlier training run whose settings are not recorded.¹

## Detection on the frozen val split and the new test set (#9)

Definitions (`pokescanner/evaluation/metrics.py`): boxes are matched one-to-one at IoU ≥ 0.5, highest confidence first. Miss rate = frames with a card where no prediction matches. False-alarm rate = frames without a card that get any prediction. Every rate has a 95% Wilson interval. Models run through `CardDetector.detect()` (conf 0.30 plus size and position filters).

Both models run at 1024 px, the training size. The script loads the `.pt` weights directly, so a TensorRT engine (640 px) is never used even where one exists (`README.md`, Known issues, explains why the two sizes give different detections).

### Frozen val split

54 frames, 41 with a card and 13 without (`configs/splits/card_detector_val.txt`, hand-drawn labels).

| Metric | v1 `card_detector.pt` | v2 `card_detector_v2.pt` |
|---|---|---|
| Miss rate (95% CI) | 0.0% (0/41) [0.0%, 8.6%] | 2.4% (1/41) [0.4%, 12.6%] |
| False-alarm rate (95% CI) | 7.7% (1/13) [1.4%, 33.3%] | 0.0% (0/13) [0.0%, 22.8%] |
| Precision, IoU ≥ 0.5 (95% CI) | 97.6% (41/42) [87.7%, 99.6%] | 100.0% (40/40) [91.2%, 100.0%] |
| Recall, IoU ≥ 0.5 (95% CI) | 100.0% (41/41) [91.4%, 100.0%] | 97.6% (40/41) [87.4%, 99.6%] |
| mAP50 | 0.995 | 0.994 |
| mAP50-95 | 0.989 | 0.990 |

Source: `results/detection_val.md` and `.json`. These are the scanner's top-ranked pick. Counting every box that passes the size filter gives the same numbers on this split.

The two models differ by one frame each way, which the intervals cannot separate. On frames from the training streams, v1 and v2 are equally good.

### New test set (edgerips, unseen stream)

321 frames from edgerips, a stream never used in training: 275 with verified labels (259 with a card, 16 without) and 46 hard frames kept apart. `presence.json` marks each frame present or absent by eye, without model output (`docs/PROGRESS.md`, 2026-12-18).

Frame level, from `presence.json` (314 frames: the 275 labelled ones plus 39 hard frames; 7 hard frames too ambiguous to call are left out). A frame counts as found if `detect()` returns anything.

| Metric (95% CI) | v1 `card_detector.pt` | v2 `card_detector_v2.pt` |
|---|---|---|
| Card found, 298 frames with a card | 99.0% (295/298) [97.1%, 99.7%] | 94.6% (282/298) [91.5%, 96.7%] |
| Card found, 259 clear frames | 100.0% (259/259) [98.5%, 100.0%] | 100.0% (259/259) [98.5%, 100.0%] |
| Card found, 39 hard frames | 92.3% (36/39) [79.7%, 97.3%] | 59.0% (23/39) [43.4%, 72.9%] |
| False trigger, 16 frames with no auction card | 62.5% (10/16) [38.6%, 81.5%] | 6.2% (1/16) [1.1%, 28.3%] |

Boxes, on the 275 labelled frames. "Top pick" is the box the scanner crops; "all boxes" is every box left after the size filter.

| Metric (95% CI) | v1 `card_detector.pt` | v2 `card_detector_v2.pt` |
|---|---|---|
| Top pick misses the card, 259 frames | 4.2% (11/259) [2.4%, 7.4%] | 0.4% (1/259) [0.1%, 2.2%] |
| Top pick precision, IoU ≥ 0.5 | 92.2% (248/269) [88.4%, 94.8%] | 99.2% (258/260) [97.2%, 99.8%] |
| All boxes recall, IoU ≥ 0.5 | 100.0% (259/259) [98.5%, 100.0%] | 100.0% (259/259) [98.5%, 100.0%] |
| All boxes precision, IoU ≥ 0.5 | 61.1% (259/424) [56.4%, 65.6%] | 98.5% (259/263) [96.2%, 99.4%] |
| mAP50 | 0.991 | 0.995 |
| mAP50-95 | 0.987 | 0.982 |

Source: `results/detection_test.md` and `.json`.

The boxes in `labels/` are v1's own drafts, checked by eye. Box metrics on them favour v1 (`data/test_unseen/README.md`), which may explain v1's higher mAP50-95. The frame-level rates were marked without model output and are fair to both.

What the test set shows:

- Both models find every clear card. They differ on hard frames, where v1 finds 36 of 39 and v2 23 of 39.
- v1 fires on 10 of the 16 frames with no auction card, v2 on 1.
- On clear frames, v1 always has a box on the card, but its top pick misses the labelled card (IoU < 0.5) in 11 of 259 frames, so the scanner's crop is off the card there. v1 returns 424 boxes on 275 frames against v2's 263. v2's top pick misses once.

### Detector v2, raw predict (already measured)

v2 is v1 fine-tuned on 852 frames (159 old, 693 new from three other streams), with card backs and booster packs labelled negative. Fixed 100 epochs, val on the frozen 54-frame split. The scanner still loads v1.

| Test set (edgerips), conf 0.30 | v1 | v2 |
|---|---|---|
| Card found, 298 present frames | 99.0% | 94.6% |
| Clear frames (259) | 100% | 100% |
| Hard frames (39: blur, two cards, half hidden) | 92.3% | 59.0% |
| False trigger, 16 frames with no auction card | 10 | 1 |
| Frozen val mAP50-95 (54 frames, hand-drawn labels) | 0.989 | 0.990 |

Source: `docs/PROGRESS.md` (2026-12-18). Raw `YOLO.predict`, not `CardDetector.detect()`.

v2 trades detections on blurred or moving frames for far fewer false triggers. The #9 run reproduces the four frame-level rows exactly through `CardDetector.detect()` (table above). The 39 hard frames are the 46 in `hard_frames/` minus 7 too ambiguous to mark (`data/test_unseen/README.md`). The val mAP50-95 row reproduces too: the #9 run gets 0.989 for v1 and 0.990 for v2 on the same 54 frames.

¹ The detection tables were first run on an Apple M1 CPU, where Ultralytics val gave lower box mAP (val mAP50-95 0.897 / 0.920, test 0.945 / 0.894) and one fewer v1 box on the test set. All rates, counts and intervals were otherwise identical. The numbers above are from the same unchanged script on the scanner's NVIDIA GPU, the hardware the scanner runs on.

## Slab accuracy (#10)

Phase 2 only measured whether OCR returned a grade, not whether the grade was right. For #10 the 39 slab frames with a label in the frozen val split (`configs/splits/slab_detector_val.txt`, unseen in training) were read by eye into `configs/splits/slab_truth.csv` (company, label type, grade). Each frame then goes through the scanner's slab decision on its own: slab YOLO at conf 0.52, a landscape-strip check on the box, CLIP and slab FAISS top-3, the scanner's score vote with its colour check, a company only if the winner scores at least 0.585 (otherwise "?"), then SlabOCR and the grade parser. The live scanner averages that vote over 3 frames and skips blurred or moving labels; a single still frame cannot do that, so the live path may do better on blurred labels.

| Metric | Result (95% CI) |
|---|---|
| Label found | 100.0% (39/39) [91.0%, 100.0%] |
| Company correct | 97.0% (32/33) [84.7%, 99.5%] |
| Label type correct | 100.0% (32/32) [89.3%, 100.0%] |
| Grade correct | 84.2% (32/38) [69.6%, 92.6%] |
| No grade returned | 15.4% (6/39) [7.2%, 29.7%] |
| OCR time, median (Mac CPU, 33 frames that ran OCR) | 2249 ms |

Source: `results/slab_accuracy.md` and `.json` (per-frame truth, prediction, FAISS top-1 and score).

How the frames are counted:

- 6 of the 39 slabs are from graders the scanner has no reference labels for (4 AGS, 1 TOC, 1 ACE). They are left out of company and label-type accuracy, since the scanner cannot name them, but their grade is scored. On 2 of them the scanner names a wrong company with confidence (AGS as PSA, TOC as CGC), on 3 it shows "?", and 1 gets no match.
- 1 frame has an unreadable label type and grade; each is left out of that field only.
- Two independent readings were made from 3× crops of each label, without seeing each other's or the model's output. They agreed on 114 of 117 fields and never gave different values; the 3 differences were one reading marking a field unreadable. Those were settled by looking at the frame again (one AGS slab matched to the same slab 17 s later) or left `unreadable`.

Where it fails:

- Company: the one miss is a heavily blurred PSA label, read as TAG (score 0.64).
- Grade: 4 misses are frames where OCR ran and found no grade (blurred or small text). 1 is the ACE slab, which got no match, so OCR never ran. The last is an AGS slab shown as "?" whose top FAISS match was CGC Pristine, so the scanner's rule set the grade to 10P without reading it.
- When the pipeline returns a grade, it is right on 32 of 33 frames.

OCR time here is on a laptop CPU, not the GPU the scanner runs on, so it is not comparable with the Phase 2 figure below.

Phase 2 slab numbers, for comparison:

| Test | Data | Result |
|---|---|---|
| Slab label detector | 69 val frames | Precision 0.975, recall 1.000, mAP50 0.989 |
| Slab pipeline | 116 labelled slab frames (the detector's own training frames) | Label found 116/116, confident company and label type 109/116, grade read by OCR 98/116 (84%), OCR company agreed with CLIP 51/54 |
| OCR speed | 116 slab labels | EasyOCR 292 ms median per label, about 3 s with GOT-OCR 2.0 |

Source: Phase 2 report, section 5. The 18 grade failures were blurred labels (OCR read nothing) or misreads such as "cristine" for "Pristine". PR #15 added the grade-parser fix for misreads like that one.

## Recognition robustness (#5)

500 catalog images (EN 250, JP 250; Pokémon 250, Trainer 250), 16 conditions, index of 59,328 cards. The undistorted image is in the index, so *none* is near 100% by construction. The drop under each distortion is the result.

### All 500 images

| Distortion | Top-1 (card_id) | Top-5 (card_id) | Top-1 name |
|---|---:|---:|---:|
| none | 98.2% | 100.0% | 99.2% |
| blur (σ=3) | 81.8% | 98.0% | 90.6% |
| blur (σ=6) | 62.6% | 90.0% | 74.6% |
| jpeg (q=30) | 88.8% | 98.6% | 94.8% |
| jpeg (q=15) | 86.0% | 98.6% | 93.0% |
| jpeg (q=5) | 78.4% | 96.4% | 88.0% |
| rotation (10°) | 71.2% | 93.2% | 81.4% |
| rotation (-25°) | 56.6% | 83.2% | 67.0% |
| perspective (15%) | 83.4% | 97.0% | 91.4% |
| perspective (30%) | 79.8% | 96.4% | 89.0% |
| low_res (100 px) | 78.6% | 97.2% | 87.4% |
| low_res (50 px) | 46.0% | 78.4% | 59.6% |
| glare (50%) | 93.0% | 99.0% | 97.2% |
| glare (85%) | 88.4% | 98.2% | 95.8% |
| brightness (×0.5) | 85.2% | 98.0% | 92.8% |
| brightness (×1.6) | 78.6% | 96.6% | 89.4% |

Source: `results/robustness.md` (per-image rows in `results/robustness.csv`).

### Top-1 by subset

| Distortion | EN | JP | Pokémon | Trainer |
|---|---:|---:|---:|---:|
| none | 99.2% | 97.2% | 99.2% | 97.2% |
| blur (σ=3) | 88.4% | 75.2% | 89.6% | 74.0% |
| blur (σ=6) | 62.0% | 63.2% | 71.6% | 53.6% |
| jpeg (q=30) | 97.2% | 80.4% | 93.6% | 84.0% |
| jpeg (q=15) | 93.6% | 78.4% | 91.2% | 80.8% |
| jpeg (q=5) | 88.0% | 68.8% | 86.4% | 70.4% |
| rotation (10°) | 71.6% | 70.8% | 82.4% | 60.0% |
| rotation (-25°) | 53.6% | 59.6% | 72.8% | 40.4% |
| perspective (15%) | 88.0% | 78.8% | 88.4% | 78.4% |
| perspective (30%) | 85.2% | 74.4% | 86.4% | 73.2% |
| low_res (100 px) | 81.2% | 76.0% | 85.6% | 71.6% |
| low_res (50 px) | 43.2% | 48.8% | 54.8% | 37.2% |
| glare (50%) | 98.8% | 87.2% | 96.8% | 89.2% |
| glare (85%) | 96.0% | 80.8% | 94.0% | 82.8% |
| brightness (×0.5) | 94.0% | 76.4% | 92.4% | 78.0% |
| brightness (×1.6) | 85.2% | 72.0% | 88.4% | 68.8% |

Source: `results/robustness.md`. Top-5 and name accuracy by subset are in the same file.

Findings, from `results/robustness.md`:

- Resolution and geometry hurt most. Compression, glare and lighting cost much less.
- Top-5 holds up much better than top-1. Many top-1 misses are the same card name in another printing (60 of the 187 misses under σ=6 blur).
- Similarity scores cannot flag errors. Under σ=6 blur a wrong top-1 scores a median 0.74 against 0.76 for a correct one, and at 50 px 0.71 against 0.73.
- All 9 misses on undistorted images are byte-identical reprint images (similarity about 1.0). No image-only matcher can separate them.
- These are catalog scans with one synthetic distortion at a time. Real frames combine several and add hands, sleeves and the detector's crop.

## Latency (#2, #3)

### Offline replay of the recognition steps

41 frames (the positive frames of the frozen card val split), before and after the fast path. Fast-path settings: skip the full-frame pass when the crop scores ≥ 0.7, card-number OCR off (`ocr_margin_below` 0.0), `fast_resize` on.

| Stage (median, ms) | Old | New |
|---|---:|---:|
| Detect | 28.3 | 27.3 |
| Encode crop | 22.3 | 23.1 |
| Search crop | 7.0 | 6.9 |
| Encode full frame | 53.0 | skipped |
| Search full frame | 6.9 | skipped |
| Card-number OCR | 43.7 | skipped |
| Total, median | 167.5 | 57.8 |
| Total, p95 | 295.8 | 70.2 |

Source: `results/replay_latency.json`, rounded to 0.1 ms. Same top-1 card both ways on 41 of 41 frames.

### Live end-to-end

22 minutes on a live Whatnot stream, TensorRT card engine (640 px), Chrome playing the stream on the same GPU. The scanner processed 2.5 frames/s.

| Measure | Frames | Median (ms) | p95 (ms) | ≤ 100 ms |
|---|---:|---:|---:|---:|
| End-to-end (grab → overlay painted) | 64 | 152.4 | 210.3 | 0% |
| Pipeline (grab → ready to push) | 3256 | 96.9 | 152.8 | 67% |
| Push → painted | 64 | 18.9 | 33.1 | 98% |
| Detect | 3256 | 45.2 | 50.5 | 100% |
| Encode crop | 3256 | 42.3 | 52.3 | 100% |
| Search crop | 3256 | 8.1 | 9.5 | 100% |
| Encode full | 218 | 52.8 | 62.0 | 100% |
| Search full | 218 | 8.1 | 9.3 | 100% |

Medians on the 64 frames that changed the overlay:

| Detect | Encode crop | Search crop | Full-frame pass (23 of 64 frames) | Pipeline total | Push → painted | End-to-end |
|---:|---:|---:|---:|---:|---:|---:|
| 47.9 | 44.6 | 8.0 | 51.4 + 8.0 | 131.0 | 18.9 | 152.4 |

Source: `results/latency.md`, raw log `results/latency_live_20261218.csv`.

Detect and crop encode take about twice as long live as in the offline replay (47.9 vs 28.3 ms and 44.6 vs 22.3 ms), because the GPU also decodes and renders the stream and serves the screen capture. In a 3-second auction 152 ms is about 5% of the time left to bid (`results/latency.md`).

### Phase 2 timing, for comparison

| Stage | Median (ms) |
|---|---:|
| YOLO | 45.6 |
| CLIP | 41.3 |
| FAISS | 8.7 |
| Card-number OCR | 86.3 |
| Total | about 180 |

Source: Phase 2 report, test 5 (a real stream frame at live size, median of 20 runs). The method differs from the Phase 3 replay, so the stage times are not directly comparable.

## Strengths

- Recognition by retrieval scales to 59,328 reference images, and new sets only need new embeddings, no retraining.
- On clean images, top-1 is 98.2% and top-5 is 100.0%. The remaining misses are identical reprint scans.
- Top-5 stays at 90% or above under every distortion tested except 50 px (78.4%) and −25° rotation (83.2%).
- Compression, glare and lighting changes cost little: top-1 stays between 78.4% and 93.0%.
- The detector finds 100% of clear cards on a stream it never saw, with v1 and v2, through the scanner's own `detect()`.
- The fast path cut offline recognition from 167.5 ms to 57.8 ms median without changing the top-1 card on any of the 41 val frames.
- Pricing and max bid are implemented and unit-tested.

## Limitations

- Live end-to-end latency (152.4 ms median) misses the 100 ms target. Detect and crop encode dominate and roughly double next to Chrome's video on the same GPU.
- v1 fires on 10 of 16 no-card frames of an unseen stream, and its top pick is the wrong box on 11 of 259 clear frames. v2 cuts these to 1 and 1 but finds only 59.0% of hard frames, against 92.3% for v1.
- Small, blurred and rotated cards drop top-1 to 46.0%, 62.6% and 56.6%. Trainer and Japanese cards are hit harder than Pokémon and English cards.
- Wrong matches score about as high as right ones, so a similarity threshold cannot flag them.
- Card identity on real stream frames is not measured: the test set has no `truth.csv` yet.
- Slab grades come back empty on 6 of 39 unseen frames, mostly blurred labels. Slabs from graders outside PSA, CGC, BGS, SGC and TAG are sometimes named as one of those five (2 of 6). The slab ground truth covers only the 39 val frames.
- The card-number OCR check read no number on any of the 41 val frames at stream resolution, so it is off by default (`README.md`, Known issues).
- The test set comes from one stream (edgerips), with 16 no-card frames, so the false-alarm rates have wide intervals.
- The test-set boxes are v1 drafts, so box metrics on them favour v1.
- The detector was trained mostly on English stream frames and finds no card in the full-resolution phone photos in `samples/`.
- 3,889 catalog entries have no image and cannot be recognised (`README.md`).

## Potential improvements

From `README.md` (Known issues) and `docs/PROGRESS.md`:

- Latency: a smaller CLIP model, or TensorRT for CLIP as already done for YOLO.
- Detection: v2 picks the right box more often and rarely fires without a card, while v1 holds up better on hard frames. Adding blurred and in-motion frames from more streams could recover v2's hard-frame recall.
- Recognition: use agreement across consecutive frames, or the OCR card-number check, instead of a score threshold.
- OCR verify: read the card number from a higher-resolution crop so the check can separate reprints.
- Evaluation: add `truth.csv` (card identity per frame) and slab frames to the test set, so top-1 and grade accuracy can be measured on real stream frames.
- Training data: more Japanese cards, promos and phone photos.

## Reproduce

Install the data first. The detector numbers need the training bundle, and the test set its own bundle.

```powershell
.\setup.ps1 -Training                              # core + training bundles
py scripts/setup/install_data.py --test            # unseen-stream test set → data/test_unseen
pytest                                             # unit tests, no GPU or data
```

| Result | Command | Output |
|---|---|---|
| Recognition robustness | `py scripts/eval/robustness.py --per-stratum 125 --seed 0` | `results/robustness.md`, `.csv`, `_examples.jpg` |
| Offline recognition latency, before vs after | `py scripts/eval/replay_latency.py` | `results/replay_latency.json` |
| Live latency, new run | `py main.py --overlay-chrome --log-latency`, then `py scripts/eval/latency_report.py output/latency_*.csv --out results/latency.md` | `results/latency.md` |
| Live latency, our run | `py scripts/eval/latency_report.py results/latency_live_20261218.csv --budget 100` | stdout, same tables as `results/latency.md` |
| Detector training metrics | `py scripts/training/retrain_yolo.py`, `py scripts/training/retrain_slab_yolo.py` | `runs/obb/*/results.csv` |
| Detection on val split (#9) | `py scripts/eval/evaluate_detection.py --name val --frames data/train_frames --labels data/train_labels --split configs/splits/card_detector_val.txt` | `results/detection_val.md`, `.json` |
| Detection on test set (#9) | `py scripts/eval/evaluate_detection.py --name test --frames data/test_unseen/frames --labels data/test_unseen/labels --presence data/test_unseen/presence.json --hard-frames data/test_unseen/hard_frames` | `results/detection_test.md`, `.json` |
| Slab accuracy (#10) | `py scripts/eval/evaluate_slabs.py` | `results/slab_accuracy.md`, `.json` |
| Demo check | `py main.py --demo`, then `samples/IMG_2959.jpeg` | Vivillon (ME03: Perfect Order) as #1 |

Commands from `README.md` (Reproducing the results), `docs/COMMANDS.md` (section 10) and `results/latency.md`. The detector v2 raw-predict table and the Phase 2 numbers have no committed script output.
