# Homework 3: Factory Scale Challenge

DataTalks.Club, Production AI Agents for Generative Media, Module 3.

Goal: generate one storybook illustration for each of 200 orders on Spot H100 Jobs, interrupt one Job partway, and check that a replacement Job finishes the batch without drawing a saved picture twice.

## Files

| File | Purpose |
|---|---|
| `build_orders.py` | Adds `gift`, `wish`, `greeting` and `prompt` to the 200-order CSV (`examples/mediafactory/data/kids.csv`) with a fixed template |
| `hw3_kids.csv` | The 200 filled orders. The IDs are unchanged. |
| `hw3_run.py` | The run controller. It is built on the course helpers in `03-batch-media-generation-at-scale/code` |
| `summary.json` | Results in the homework template format (added after the run) |
| `summary-details.json` | Supporting data: limits, per-Job timings, resume proof and verdicts (added after the run) |

## Design

- **Idea**: a storybook scene of each child using their gift on Christmas morning. `gift` is the first item on the wishlist.
- **Groups**: 8 groups of 25. Each group is one Spot Job (`gpu-h100-sxm`, `--preemptible --follows-spot-price`, 1 h timeout) running the Module 1 worker with `--step text --step illustration`. Up to `PARALLEL` Jobs run at a time.
- **Interruption**: group `g01` runs the lesson 3.2 pausing worker. After 5 complete pictures are saved, the controller cancels the Job and fingerprints the saved PNGs (`before-resume.json`). It then submits `g01-resume` with only the missing IDs.
- **Proof**: the IDs the replacement actually drew are read from its `metrics_batch.json` illustration timings. The run records their intersection with the saved IDs as `regenerated_count`, and re-checks the original SHA-256 fingerprints.
- **Review**: every saved picture is checked by `review_picture` (Gemma 3 27B judge) against a custom brief: *must show a child using the gift; must not show lettering or logos.*
- **Limits**: the budget, deadline and minimum pass rate are set before launch. If the worst case exceeds the budget, nothing is submitted. Before each new pair of Jobs, the controller checks the elapsed time, the estimated spend and the cumulative pass rate, and stops if any limit is reached.
- **Cost**: GPU cost is the create-to-finish time of every Job, including the interrupted one and its replacement, multiplied by the spot rate read from the console on the day of the run. Judge cost is the tokens used at the Token Factory list price. Disk and storage are not included.

## Run (Nebius Cloud Shell)

```bash
export BUCKET=<bucket>  SPOT_RATE=<H100 spot USD/GPU-h today>
cd 03-batch-media-generation-at-scale/code
uv run python hw3_run.py
```
