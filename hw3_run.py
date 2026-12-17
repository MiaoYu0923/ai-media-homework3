"""Homework 3: Factory Scale Challenge.

200 orders -> 8 groups of 25 on Spot H100 Jobs. Group g01 is interrupted after PAUSE_AFTER
pictures, and a replacement Job draws only the missing orders. Every saved picture is reviewed
by the Module 2 judge with a custom brief. The run stops early if a limit is reached.

Put this file and hw3_kids.csv in 03-batch-media-generation-at-scale/code/ and run from there:

    export BUCKET=<your bucket>  SPOT_RATE=<current H100 spot USD per GPU-hour>
    uv run python hw3_run.py

Re-running with the same RUN_ID resumes: Job receipts and review results are copied to the
bucket after every step, and the course helpers reuse an existing Job instead of submitting it
again.
"""

import asyncio
import json
import os
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE1_CODE = HERE.parents[1] / "01-consistent-media-generation-on-serverless-gpus" / "code"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(MODULE1_CODE))

from batch_costs import review_picture  # noqa: E402
from batch_inference import load_kids  # noqa: E402  (Module 1 worker's own validation)
from batch_jobs import TERMINAL, SpotBatch, read_rows, wait_for_jobs  # noqa: E402
from module2 import LLMPrice, check_judge_account, live_judge  # noqa: E402
from spot_resume import (  # noqa: E402
    cancel_and_wait,
    drawn_order_ids,
    finished_time,
    fingerprints,
    first_snapshot,
    job_info,
    save_json,
    submit_pausing_worker,
    wait_for_pictures,
)

# ---- Limits, chosen before launch ---------------------------------------------------------------
BUDGET_USD = float(os.getenv("BUDGET_USD", "5.00"))
DEADLINE_MIN = float(os.getenv("DEADLINE_MIN", "90"))
MIN_ACCEPTANCE = float(os.getenv("MIN_ACCEPTANCE", "0.30"))

# ---- Run settings -------------------------------------------------------------------------------
RUN_ID = os.getenv("RUN_ID", "hw3-run1")
PARALLEL = int(os.getenv("PARALLEL", "2"))  # available preemptible VM slots
GROUP_SIZE = 25
PAUSE_AFTER = int(os.getenv("PAUSE_AFTER", "5"))
INTERRUPTED = "g01"
RESUME = "g01-resume"
SPOT_RATE = float(os.environ["SPOT_RATE"])  # USD per H100 GPU-hour, read from the console today
JUDGE_PRICE = LLMPrice(input_per_m=0.10, output_per_m=0.30)  # gemma-3-27b-it, as in lesson 3.3
REVIEW_ALLOWANCE_USD = 0.001  # per picture, ~5x the lesson's measured judge cost
WAVE_ALLOWANCE_MIN = 10  # expected life of one Job: ~7 min startup + load, <1 min drawing

ORDERS_CSV = HERE / "hw3_kids.csv"
RESULTS = Path.home() / "hw3-results"


def now() -> datetime:
    return datetime.now(UTC)


def brief_for(order: dict[str, str]) -> str:
    """The homework's example brief, with the gift used in the prompt."""
    return (
        f"Storybook scene: {order['prompt']}\n"
        f"Must show: a child using this gift: {order['gift']}.\n"
        "Must not show: lettering or logos."
    )


# ---- Keep local receipts in the bucket, because Cloud Shell deletes files after an hour ---------
def state_key(batch: SpotBatch, relative: str) -> str:
    return f"{batch.prefix}/_controller/{relative}"


def restore_local(batch: SpotBatch) -> None:
    pages = batch.s3.get_paginator("list_objects_v2").paginate(
        Bucket=batch.bucket, Prefix=state_key(batch, "")
    )
    restored = 0
    for page in pages:
        for item in page.get("Contents", []):
            relative = item["Key"][len(state_key(batch, "")) :]
            target = batch.folder / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                body = batch.s3.get_object(Bucket=batch.bucket, Key=item["Key"])["Body"]
                target.write_bytes(body.read())
                restored += 1
    if restored:
        print(f"Restored {restored} receipt files from the bucket (resuming {RUN_ID}).")


def backup_local(batch: SpotBatch) -> None:
    for path in batch.folder.rglob("*"):
        if path.is_file() and path.suffix != ".png":
            relative = path.relative_to(batch.folder).as_posix()
            batch.s3.put_object(
                Bucket=batch.bucket, Key=state_key(batch, relative), Body=path.read_bytes()
            )


def load_state(batch: SpotBatch) -> dict:
    path = batch.folder / "hw3-state.json"
    return json.loads(path.read_text()) if path.exists() else {"jobs": {}, "timings": {}}


def save_state(batch: SpotBatch, state: dict) -> None:
    (batch.folder / "hw3-state.json").write_text(json.dumps(state, indent=2))
    backup_local(batch)


# ---- Measurements -------------------------------------------------------------------------------
def record_timing(batch: SpotBatch, state: dict, label: str) -> None:
    """Create-to-finish time of a terminal Job (the interrupted one uses the cancel time)."""
    job = job_info(state["jobs"][label])
    fallback = "before-resume.json" if label == INTERRUPTED else None
    try:
        finished, estimated = finished_time(batch, label, job, fallback_key=fallback), False
    except ValueError:  # e.g. a Spot loss with no end time: the time we saw it is an upper bound
        finished, estimated = now(), True
    state["timings"][label] = {
        "job_id": state["jobs"][label],
        "state": job["status"]["state"],
        "created": job["metadata"]["created_at"],
        "finished": finished.isoformat(),
        "finished_is_upper_bound": estimated,
    }


def gpu_seconds(state: dict) -> float:
    return sum(
        (datetime.fromisoformat(t["finished"]) - datetime.fromisoformat(t["created"])).total_seconds()
        for t in state["timings"].values()
    )


def peak_parallel(state: dict) -> int:
    events = []
    for t in state["timings"].values():
        events.append((datetime.fromisoformat(t["created"]), 1))
        events.append((datetime.fromisoformat(t["finished"]), -1))
    running = peak = 0
    for _, step in sorted(events, key=lambda e: (e[0], e[1])):
        running += step
        peak = max(peak, running)
    return peak


def judge_usd(reviews: dict[str, dict]) -> float:
    return sum(JUDGE_PRICE.cost(r.get("tokens_in", 0), r.get("tokens_out", 0)) for r in reviews.values())


def saved(reviews: dict[str, dict]) -> int:
    """Distinct orders with a complete, decodable PNG."""
    return sum(r["verdict"] not in {"MISSING", "INVALID"} for r in reviews.values())


def counts(reviews: dict[str, dict]) -> tuple[int, int]:
    reviewed = sum(
        r["verdict"] not in {"MISSING", "INVALID", "JUDGE_ERROR"} for r in reviews.values()
    )
    accepted = sum(r["verdict"] == "PASS" for r in reviews.values())
    return reviewed, accepted


async def review_group(batch, judge, label, job_id, orders, reviews) -> None:
    gate = asyncio.Semaphore(4)

    async def one(order):
        async with gate:
            error = None
            for _ in range(3):  # the judge API sometimes rejects a request (HTTP 400): retry
                try:
                    reviews[order["id"]] = await review_picture(
                        batch, label, job_id, order, judge, brief=brief_for(order)
                    )
                    return
                except Exception as exc:  # noqa: BLE001
                    error = exc
            # Keep going: the picture is saved but has no verdict. It counts as not accepted.
            print(f"Judge failed 3 times on {order['id']}: {type(error).__name__}", flush=True)
            reviews[order["id"]] = {
                "id": order["id"], "job_id": job_id, "verdict": "JUDGE_ERROR",
                "reasons": [str(error)[:300]], "tokens_in": 0, "tokens_out": 0,
            }

    await asyncio.gather(*(one(o) for o in orders))
    reviewed, accepted = counts(reviews)
    print(f"Reviewed {label}: total {accepted} PASS / {reviewed} reviewed", flush=True)


def limit_reached(state: dict, reviews: dict, groups_left: int) -> str | None:
    """Check the three limits before starting another wave of Jobs."""
    elapsed = (now() - datetime.fromisoformat(state["first_submit"])).total_seconds() / 60
    if elapsed + WAVE_ALLOWANCE_MIN > DEADLINE_MIN:
        return f"deadline_limit: {elapsed:.1f} min used of {DEADLINE_MIN:.0f}"
    spent = gpu_seconds(state) / 3600 * SPOT_RATE + judge_usd(reviews)
    next_wave = PARALLEL * WAVE_ALLOWANCE_MIN / 60 * SPOT_RATE
    pending_reviews = groups_left * GROUP_SIZE * REVIEW_ALLOWANCE_USD
    if spent + next_wave + pending_reviews > BUDGET_USD:
        return f"budget_limit: ${spent:.4f} spent of ${BUDGET_USD:.2f}"
    reviewed, accepted = counts(reviews)
    if reviewed and accepted / reviewed < MIN_ACCEPTANCE:
        return f"acceptance_rate_below_minimum: {accepted}/{reviewed} < {MIN_ACCEPTANCE:.0%}"
    return None


# ---- The run ------------------------------------------------------------------------------------
async def main() -> None:
    bucket = os.environ["BUCKET"]
    orders = read_rows(ORDERS_CSV)
    load_kids(len(orders), ORDERS_CSV)  # raises if a row lacks wish, greeting or prompt
    assert len(orders) == 200 and len({o["id"] for o in orders}) == 200
    print("Orders validated with load_kids: 200 rows")
    groups = {
        f"g{i + 1:02d}": orders[i * GROUP_SIZE : (i + 1) * GROUP_SIZE] for i in range(8)
    }

    # Refuse to rent a GPU if the worst case could exceed the budget (as in lesson 3.4).
    worst = PARALLEL * DEADLINE_MIN / 60 * SPOT_RATE + len(orders) * REVIEW_ALLOWANCE_USD
    print(
        f"Limits: budget ${BUDGET_USD:.2f} · deadline {DEADLINE_MIN:.0f} min · min acceptance "
        f"{MIN_ACCEPTANCE:.0%} · spot rate ${SPOT_RATE}/GPU-h · worst case ${worst:.2f}"
    )
    if worst > BUDGET_USD:
        raise SystemExit("Worst case exceeds the budget. Nothing was submitted.")

    batch = SpotBatch(bucket, run_id=RUN_ID)
    restore_local(batch)
    batch.show_account()
    await check_judge_account()
    judge = live_judge()
    state = load_state(batch)
    state.setdefault(
        "limits",
        {
            "budget_usd": BUDGET_USD,
            "deadline_min": DEADLINE_MIN,
            "min_acceptance": MIN_ACCEPTANCE,
            "spot_usd_per_gpu_hour": SPOT_RATE,
            "spot_rate_read_at": now().date().isoformat(),
            "parallel": PARALLEL,
        },
    )
    reviews: dict[str, dict] = {}

    try:
        names = list(groups)
        waves = [names[i : i + PARALLEL] for i in range(0, len(names), PARALLEL)]
        for number, wave in enumerate(waves):
            done = all(label in state["timings"] for label in wave)
            if number and not done:
                left = sum(len(w) for w in waves[number:])
                reason = limit_reached(state, reviews, left)
                if reason:
                    state["stopped"] = reason
                    print("STOP:", reason)
                    break

            running = {}
            for label in wave:
                if label == INTERRUPTED:
                    state["jobs"][label] = submit_pausing_worker(
                        batch, label, groups[label], pause_after=PAUSE_AFTER
                    )
                else:
                    state["jobs"][label] = batch.submit(label, groups[label])
                    running[label] = state["jobs"][label]
                state.setdefault("first_submit", now().isoformat())
                save_state(batch, state)

            if INTERRUPTED in wave:
                # Interrupt g01 after PAUSE_AFTER complete pictures, then resume the rest.
                job_id = state["jobs"][INTERRUPTED]
                if INTERRUPTED not in state["timings"]:
                    wait_for_pictures(batch, job_id, INTERRUPTED, PAUSE_AFTER)
                    print("Final state:", cancel_and_wait(job_id, INTERRUPTED))
                before = first_snapshot(batch, INTERRUPTED)
                record_timing(batch, state, INTERRUPTED)
                remaining = [o for o in groups[INTERRUPTED] if o["id"] not in before]
                print(f"Saved before interruption: {len(before)} · sent to replacement: {len(remaining)}")
                state["completed_before_interruption"] = sorted(before)
                state["jobs"][RESUME] = batch.submit(RESUME, remaining)
                running[RESUME] = state["jobs"][RESUME]
                save_state(batch, state)

            states = wait_for_jobs({k: v for k, v in running.items() if k not in state["timings"]})
            for label in running:
                if label not in state["timings"]:
                    record_timing(batch, state, label)
                    print(f"{label} finished as {states.get(label, state['timings'][label]['state'])}")
            save_state(batch, state)

            # Review this wave's pictures (the GPUs are already released).
            for label in wave:
                if label == INTERRUPTED:
                    kept = [o for o in groups[label] if o["id"] in before]
                    rest = [o for o in groups[label] if o["id"] not in before]
                    await review_group(batch, judge, label, state["jobs"][label], kept, reviews)
                    await review_group(batch, judge, RESUME, state["jobs"][RESUME], rest, reviews)
                else:
                    await review_group(batch, judge, label, state["jobs"][label], groups[label], reviews)
            save_state(batch, state)

            if INTERRUPTED in wave:
                # Proof: which IDs the replacement drew, and are the original files unchanged?
                drawn = drawn_order_ids(batch, RESUME)
                after = fingerprints(batch, INTERRUPTED)
                unchanged = all(
                    after.get(i, {}).get("sha256") == before[i]["sha256"]
                    and after[i]["last_modified"] == before[i]["last_modified"]
                    for i in before
                )
                state["resume_proof"] = {
                    "generated_on_resume": sorted(drawn),
                    "regenerated_ids": sorted(drawn & set(before)),
                    "drew_exactly_the_missing_ids": drawn == {o["id"] for o in remaining},
                    "original_fingerprints_unchanged": unchanged,
                }
                print("Resume proof:", json.dumps(state["resume_proof"], indent=2))
                save_state(batch, state)
        else:
            state["stopped"] = None
    except BaseException:
        traceback.print_exc()
        active = {}
        for label, job_id in state["jobs"].items():
            if job_info(job_id)["status"]["state"] not in TERMINAL:
                active[label] = job_id
        if active:
            print("Unexpected stop. Cancelling active Jobs so they stop billing:", active)
            for label, job_id in active.items():
                cancel_and_wait(job_id, label)
        save_state(batch, state)
        raise

    # ---- summary.json -------------------------------------------------------------------------
    finished = now()
    reviewed, accepted = counts(reviews)
    gpu = gpu_seconds(state) / 3600 * SPOT_RATE
    judge_cost = judge_usd(reviews)
    proof = state.get("resume_proof", {})
    first = min(datetime.fromisoformat(t["created"]) for t in state["timings"].values())
    wall = (finished - first).total_seconds() / 60
    completed = saved(reviews)  # distinct orders with a complete, decodable PNG
    outcome = (
        f"completed: {completed}/200 orders have a picture"
        if not state.get("stopped")
        else f"stopped by {state['stopped']}; {completed}/200 orders have a picture"
    )
    summary = {
        "records": 200,
        "completed_records": completed,
        "outcome": outcome,
        "job_ids": [state["jobs"][k] for k in state["jobs"]],
        "peak_parallel_jobs": peak_parallel(state),
        "actual_wall_min": round(wall, 1),
        "total_cost_usd": round(gpu + judge_cost, 4),
        "accepted_illustrations": accepted,
        "reviewed_illustrations": reviewed,
        "completed_before_interruption": state.get("completed_before_interruption", []),
        "generated_on_resume": proof.get("generated_on_resume", []),
        "regenerated_count": len(proof.get("regenerated_ids", [])) if proof else None,
    }
    details = {
        "run_id": RUN_ID,
        "limits": state["limits"],
        "gpu_hours": round(gpu_seconds(state) / 3600, 4),
        "gpu_usd_estimate": round(gpu, 4),
        "judge_usd_estimate": round(judge_cost, 6),
        "judge_usd_per_million": JUDGE_PRICE.model_dump(),
        "cost_basis": "one H100 per Job, create-to-finish time x one spot rate; excludes disk and storage",
        "wall_clock": {"first_job_created": first.isoformat(), "final_outcome": finished.isoformat()},
        "timings": state["timings"],
        "resume_proof": proof,
        "verdicts": {i: r["verdict"] for i, r in sorted(reviews.items())},
    }
    save_json(batch, "summary.json", summary)
    save_json(batch, "summary-details.json", details)
    save_state(batch, state)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    (RESULTS / "summary-details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to s3://{bucket}/{batch.prefix}/summary.json and {RESULTS}")


if __name__ == "__main__":
    asyncio.run(main())
