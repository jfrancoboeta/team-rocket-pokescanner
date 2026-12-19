# Card detector: test

275 frames (0 without a label skipped). CardDetector.detect(), YOLO conf 0.30. Rate (k/n) [95% Wilson interval].

## scanner pick

| Metric | card_detector.pt | card_detector_v2.pt |
|---|---|---|
| miss rate | 4.2% (11/259) [2.4%, 7.4%] | 0.4% (1/259) [0.1%, 2.2%] |
| false alarm rate | 62.5% (10/16) [38.6%, 81.5%] | 6.2% (1/16) [1.1%, 28.3%] |
| precision | 92.2% (248/269) [88.4%, 94.8%] | 99.2% (258/260) [97.2%, 99.8%] |
| recall | 95.8% (248/259) [92.6%, 97.6%] | 99.6% (258/259) [97.8%, 99.9%] |

## all boxes

| Metric | card_detector.pt | card_detector_v2.pt |
|---|---|---|
| miss rate | 0.0% (0/259) [0.0%, 1.5%] | 0.0% (0/259) [0.0%, 1.5%] |
| false alarm rate | 62.5% (10/16) [38.6%, 81.5%] | 6.2% (1/16) [1.1%, 28.3%] |
| precision | 61.1% (259/424) [56.4%, 65.6%] | 98.5% (259/263) [96.2%, 99.4%] |
| recall | 100.0% (259/259) [98.5%, 100.0%] | 100.0% (259/259) [98.5%, 100.0%] |

## Ultralytics val

| Metric | card_detector.pt | card_detector_v2.pt |
|---|---|---|
| map50 | 0.991 | 0.995 |
| map50-95 | 0.987 | 0.982 |

## Frame level (presence file, marked by eye)

| Metric | card_detector.pt | card_detector_v2.pt |
|---|---|---|
| card found | 99.0% (295/298) [97.1%, 99.7%] | 94.6% (282/298) [91.5%, 96.7%] |
| card found clear | 100.0% (259/259) [98.5%, 100.0%] | 100.0% (259/259) [98.5%, 100.0%] |
| card found hard | 92.3% (36/39) [79.7%, 97.3%] | 59.0% (23/39) [43.4%, 72.9%] |
| false trigger | 62.5% (10/16) [38.6%, 81.5%] | 6.2% (1/16) [1.1%, 28.3%] |
