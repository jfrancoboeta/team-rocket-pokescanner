# Card detector: val

54 frames (0 without a label skipped). CardDetector.detect(), YOLO conf 0.30. Rate (k/n) [95% Wilson interval].

## scanner pick

| Metric | card_detector.pt | card_detector_v2.pt |
|---|---|---|
| miss rate | 0.0% (0/41) [0.0%, 8.6%] | 2.4% (1/41) [0.4%, 12.6%] |
| false alarm rate | 7.7% (1/13) [1.4%, 33.3%] | 0.0% (0/13) [0.0%, 22.8%] |
| precision | 97.6% (41/42) [87.7%, 99.6%] | 100.0% (40/40) [91.2%, 100.0%] |
| recall | 100.0% (41/41) [91.4%, 100.0%] | 97.6% (40/41) [87.4%, 99.6%] |

## all boxes

| Metric | card_detector.pt | card_detector_v2.pt |
|---|---|---|
| miss rate | 0.0% (0/41) [0.0%, 8.6%] | 2.4% (1/41) [0.4%, 12.6%] |
| false alarm rate | 7.7% (1/13) [1.4%, 33.3%] | 0.0% (0/13) [0.0%, 22.8%] |
| precision | 97.6% (41/42) [87.7%, 99.6%] | 100.0% (40/40) [91.2%, 100.0%] |
| recall | 100.0% (41/41) [91.4%, 100.0%] | 97.6% (40/41) [87.4%, 99.6%] |

## Ultralytics val

| Metric | card_detector.pt | card_detector_v2.pt |
|---|---|---|
| map50 | 1.000 | 0.999 |
| map50-95 | 0.897 | 0.920 |
