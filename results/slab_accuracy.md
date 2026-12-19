# Slab pipeline accuracy

Hand-read labels in `configs/splits/slab_truth.csv`. One frame at a time: slab YOLO conf 0.52, slab FAISS vote, company only if confidence >= 0.585, SlabOCR grade. Rate (k/n) [95% Wilson interval].

| Metric | val (39 frames) |
|---|---|
| label found | 100.0% (39/39) [91.0%, 100.0%] |
| company correct | 97.0% (32/33) [84.7%, 99.5%] |
| label type correct | 100.0% (32/32) [89.3%, 100.0%] |
| grade correct | 84.2% (32/38) [69.6%, 92.6%] |
| no grade returned | 15.4% (6/39) [7.2%, 29.7%] |
| graders the scanner does not support | 6 |
| OCR time, median | 2249 ms |
