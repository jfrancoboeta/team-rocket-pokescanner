# Contributing

## Workflow

1. Branch from `main`: `feature/<short-name>`, `fix/<short-name>` or `data/<short-name>`.
2. Keep PRs focused: one feature or fix each. Data refreshes go in their own PR (they only touch committed data like `slab_labels/`, or come with a new bundle link).
3. Before pushing:
   ```powershell
   ruff check .
   pytest
   py main.py --demo        # try samples/IMG_2959.jpeg: #1 should be Vivillon (ME03: Perfect Order), ≈0.87–0.90
   ```
4. In the PR description, say **how you tested it**: demo images, a live stream, or `--test-slab-prices`.
5. Add an entry to [docs/PROGRESS.md](docs/PROGRESS.md) for anything non-trivial, **especially approaches you tried and dropped**.

## Code style

- **Python:** the live scanner is a set of flat functions inside the `run_scanner()` closure (not classes). Mutable state uses one-element lists (`_scan_counter = [0]`) so nested functions can mutate it. Follow the pattern when editing the loop.
- Background work goes through `_pc_executor` (`ThreadPoolExecutor`, 4 workers). Every background task checks `_scan_counter[0] != scan_id` at the start and between steps, and bails out if a newer scan started.
- Resolve files through `pokescanner.paths` (or `PROJECT_ROOT` in scripts). Never rely on the current working directory.
- Comments only when the *why* isn't obvious.
- Prefer editing existing code over adding abstractions.
- **JS:** vanilla, no frameworks, everything inline in `pokescanner/overlay/static/overlay.html`.
- Scripts live in `scripts/<stage>/` and define `PROJECT_ROOT = Path(__file__).resolve().parents[2]` (a test enforces this).

## Large files

Never commit card images, embeddings, the price DB or mapping JSONs: `.gitignore` already excludes them. If your change needs new data, rebuild the bundle (`py scripts/setup/make_data_bundle.py`, which records size + checksum), upload it, paste the URL into `configs/data_sources.json`, and commit that file (see [docs/COMMANDS.md §8](docs/COMMANDS.md#8-data-bundle)). Model weights (`models/*.pt`, ~7 MB each) are committed; `.engine` / `.onnx` files are not.

## Changing the overlay protocol

`OverlayUpdate` / `OverlayCard` (`overlay/server.py`) and the `slab_info` shape are shared with `overlay.html`. Update both sides and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#overlay-protocol) in the same PR.
