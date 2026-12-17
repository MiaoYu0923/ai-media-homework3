"""Homework 3: review the 200 saved pictures again, without any GPU Jobs.

In the first pass, Token Factory returned HTTP 400 ("Conversation roles must alternate") for
every judge request made through the pydantic-ai Agent, so all 200 reviews ended as JUDGE_ERROR.
This script keeps the lesson's `review_picture` and passes it a judge that sends one plain user
message to the same model (google/gemma-3-27b-it). The message carries the same instructions,
the same brief and the same JSON schema. The GPU timings and Job IDs from the first pass stay
as they are. The first-pass summary is kept in the bucket as summary-first-pass.json.

    uv run python hw3_rejudge.py --one   # one picture first (costs a fraction of a cent)
    uv run python hw3_rejudge.py         # all 200, then update summary.json
"""

import asyncio
import base64
import json
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from openai import AsyncOpenAI  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from pydantic_ai import UnexpectedModelBehavior  # noqa: E402

from batch_costs import review_picture  # noqa: E402
from batch_jobs import SpotBatch, read_rows  # noqa: E402
from module2 import INSTRUCTIONS, VISION_MODEL, LLMPrice, Review, judge_model  # noqa: E402
from spot_resume import save_json  # noqa: E402

RUN_ID = os.getenv("RUN_ID", "hw3-run1")
JUDGE_PRICE = LLMPrice(input_per_m=0.10, output_per_m=0.30)
SCHEMA = {"type": "json_schema", "json_schema": {"name": "review", "schema": Review.model_json_schema()}}


class DirectJudge:
    """Has the `run` method that review_once calls, using one user message per review."""

    def __init__(self) -> None:
        judge_model()  # loads NEBIUS_API_KEY the same way as the lessons
        self.client = AsyncOpenAI(
            base_url="https://api.tokenfactory.nebius.com/v1/", api_key=os.environ["NEBIUS_API_KEY"]
        )

    async def run(self, parts, usage):
        brief, image = parts
        picture = base64.b64encode(image.data).decode()
        response = await self.client.chat.completions.create(
            model=VISION_MODEL,
            temperature=0,
            response_format=SCHEMA,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": (
                        f"{INSTRUCTIONS}\n\n{brief}\n\n"
                        "Answer with JSON only: verdict (PASS or RETRY), problems (list of strings), fix (string)."
                    )},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{picture}"}},
                ],
            }],
        )
        usage.input_tokens += response.usage.prompt_tokens
        usage.output_tokens += response.usage.completion_tokens
        try:
            return SimpleNamespace(output=Review.model_validate_json(response.choices[0].message.content))
        except ValidationError as exc:
            raise UnexpectedModelBehavior(f"Judge answer did not match the schema: {exc}") from exc


def brief_for(order: dict[str, str]) -> str:
    return (
        f"Storybook scene: {order['prompt']}\n"
        f"Must show: a child using this gift: {order['gift']}.\n"
        "Must not show: lettering or logos."
    )


def read_json(batch: SpotBatch, name: str) -> dict:
    body = batch.s3.get_object(Bucket=batch.bucket, Key=f"{batch.prefix}/{name}")["Body"]
    return json.loads(body.read())


async def main(only_one: bool) -> None:
    batch = SpotBatch(os.environ["BUCKET"], run_id=RUN_ID)
    summary = read_json(batch, "summary.json")
    details = read_json(batch, "summary-details.json")
    jobs = {label: t["job_id"] for label, t in details["timings"].items()}
    before = set(summary["completed_before_interruption"])
    orders = read_rows(HERE / "hw3_kids.csv")

    def label_of(index: int, order: dict) -> str:
        group = f"g{index // 25 + 1:02d}"
        if group == "g01" and order["id"] not in before:
            return "g01-resume"
        return group

    work = [(label_of(i, o), o) for i, o in enumerate(orders)]
    judge = DirectJudge()
    if only_one:
        label, order = work[0]
        review = await review_picture(batch, label, jobs[label], order, judge, brief=brief_for(order))
        print(order["id"], label, review["verdict"], review.get("reasons"), review.get("tokens_in"), review.get("tokens_out"))
        return

    reviews: dict[str, dict] = {}
    gate = asyncio.Semaphore(4)

    async def one(label, order):
        async with gate:
            for attempt in range(3):
                try:
                    reviews[order["id"]] = await review_picture(
                        batch, label, jobs[label], order, judge, brief=brief_for(order)
                    )
                    return
                except Exception as exc:  # noqa: BLE001
                    error = exc
            print(f"Judge failed 3 times on {order['id']}: {error}", flush=True)
            reviews[order["id"]] = {"id": order["id"], "verdict": "JUDGE_ERROR", "reasons": [str(error)[:300]],
                                    "tokens_in": 0, "tokens_out": 0}

    started = datetime.now(UTC)
    await asyncio.gather(*(one(label, order) for label, order in work))
    finished = datetime.now(UTC)

    verdicts = Counter(r["verdict"] for r in reviews.values())
    reviewed = sum(v for k, v in verdicts.items() if k not in {"MISSING", "INVALID", "JUDGE_ERROR"})
    accepted = verdicts.get("PASS", 0)
    judge_usd = sum(JUDGE_PRICE.cost(r.get("tokens_in", 0), r.get("tokens_out", 0)) for r in reviews.values())
    print("Verdicts:", dict(verdicts), "· judge cost $", round(judge_usd, 6))

    # Keep the first pass, then update only the review and cost fields.
    save_json(batch, "summary-first-pass.json", summary)
    save_json(batch, "summary-details-first-pass.json", details)
    summary["accepted_illustrations"] = accepted
    summary["reviewed_illustrations"] = reviewed
    summary["total_cost_usd"] = round(details["gpu_usd_estimate"] + judge_usd, 4)
    details["judge_usd_estimate"] = round(judge_usd, 6)
    details["verdicts"] = {i: r["verdict"] for i, r in sorted(reviews.items())}
    details["rejudge"] = {
        "why": "first pass: HTTP 400 'Conversation roles must alternate' on every pydantic-ai judge call",
        "how": "review_picture with a judge that sends one user message (same model, instructions, brief, schema)",
        "started": started.isoformat(),
        "finished": finished.isoformat(),
        "note": "actual_wall_min covers the run (first submission to the end of the first pass); the re-review ran later",
    }
    save_json(batch, "summary.json", summary)
    save_json(batch, "summary-details.json", details)
    results = Path.home() / "hw3-results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "summary.json").write_text(json.dumps(summary, indent=2))
    (results / "summary-details.json").write_text(json.dumps(details, indent=2))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in summary.items()}, indent=2))


if __name__ == "__main__":
    asyncio.run(main("--one" in sys.argv))
