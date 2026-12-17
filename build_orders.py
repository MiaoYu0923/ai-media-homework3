"""Homework 3: fill in wish, greeting and prompt for the 200-order CSV.

Input : examples/mediafactory/data/kids.csv  (id,name,age,wishlist)
Output: hw3_kids.csv  (id,name,age,wishlist,gift,wish,greeting,prompt)

Idea: a storybook scene of each child using their gift (matches the homework's judge brief).
The prompts are filled in with a fixed template, so this step costs nothing.
`gift` is the first item of the wishlist; the brief and the prompt both use it.
"""

import csv
import sys
from pathlib import Path

# Avoid brand names in prompts (the brief says: no lettering or logos).
RENAME = {"lego set": "building brick set"}


def first_gift(wishlist: str) -> str:
    gift = wishlist.split(",")[0].strip().lower()
    for article in ("a ", "an "):
        if gift.startswith(article):
            gift = gift[len(article):]
    return RENAME.get(gift, gift)


def who(age: int) -> str:
    return f"{age}-year-old child" if age <= 12 else f"{age}-year-old teenager"


def fill(row: dict[str, str]) -> dict[str, str]:
    name, age = row["name"].strip(), int(row["age"])
    gift = first_gift(row["wishlist"])
    return {
        **row,
        "gift": gift,
        "wish": f"Dear {name}, I hope your new {gift} brings you many happy hours. Merry Christmas!",
        "greeting": f"Merry Christmas, {name}!",
        "prompt": (
            f"A warm, whimsical children's storybook illustration of a happy {who(age)} "
            f"joyfully using their new {gift} in a cozy living room on Christmas morning. "
            f"The child and their {gift} are clearly visible in the center of the picture. "
            "A decorated Christmas tree and soft fairy lights in the background, "
            "soft watercolor style, gentle warm colors. "
            "No text, no letters, no words, no logos, no signatures."
        ),
    }


def main(source: Path, target: Path) -> None:
    with source.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    filled = [fill(r) for r in rows]
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filled[0]))
        writer.writeheader()
        writer.writerows(filled)
    print(f"Wrote {len(filled)} orders to {target}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("hw3_kids.csv"))
