# Live latency (end-to-end)

Measured 2026-12-18 on a live Whatnot stream for 22 minutes: `py main.py --overlay-chrome --log-latency`, RTX 5090 Laptop, TensorRT card engine (640 px), Chrome playing the stream on the same GPU. Raw log: `results/latency_live_20261218.csv`. Reproduce: `py scripts/eval/latency_report.py results/latency_live_20261218.csv --budget 100`.

**Result: the 100 ms budget is not met live.** Capture to overlay painted: median **152.4 ms**, p95 **210.3 ms** over the 64 frames that changed the overlay (a new card on screen). The scanner processed 2.5 frames/s.

Where the time goes on those 64 frames (medians, ms):

| Detect | Encode crop | Search crop | Full-frame pass (23 of 64 frames) | Pipeline total | Push → painted | End-to-end |
|---:|---:|---:|---:|---:|---:|---:|
| 47.9 | 44.6 | 8.0 | 51.4 + 8.0 | 131.0 | 18.9 | 152.4 |

Detect and CLIP encode each take about twice as long live as in the offline replay on validation frames (`results/replay_latency.json`: 28.3 and 22.3 ms), where they ran alone on the GPU. Live, the GPU also decodes and renders the stream in Chrome and serves the screen capture. In a 3-second auction 152 ms is about 5% of the time left to bid.

### All processed frames (3256)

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

Recognition path counts: CROP 3256
