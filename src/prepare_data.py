import argparse
import json
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SOURCE_NAME = "musique_ans_v1.0_dev.jsonl"
SOURCE_URL = f"https://huggingface.co/datasets/bdsaglam/musique/resolve/main/{SOURCE_NAME}"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def download_dataset(path):
    if path.exists():
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with urlopen(SOURCE_URL, timeout=60) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        temporary.replace(path)


def prepare_dataset(source, limit, seed):
    candidates = [row for row in read_jsonl(source) if row["answerable"]]
    selected = random.Random(seed).sample(candidates, limit)

    corpus = {}
    questions = []
    for row in selected:
        supporting_ids = set()
        for paragraph in row["paragraphs"]:
            title = " ".join(paragraph["title"].split())
            text = " ".join(paragraph["paragraph_text"].split())
            if not text:
                continue

            key = (title.casefold(), text)
            document = corpus.setdefault(
                key, {"id": f"p{len(corpus) + 1:04}", "title": title, "text": text}
            )
            if paragraph["is_supporting"]:
                supporting_ids.add(document["id"])

        questions.append(
            {
                "id": row["id"],
                "question": row["question"].strip(),
                "answers": [row["answer"], *row["answer_aliases"]],
                "hops": len(row["question_decomposition"]),
                "supporting_ids": sorted(supporting_ids),
            }
        )

    return {
        "source": source.name,
        "seed": seed,
        "documents": list(corpus.values()),
        "questions": questions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use an existing MuSiQue JSONL file")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "prepared.json")
    parser.add_argument("--limit", type=int, default=30, help="Number of questions to sample")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    source = args.source or DATA_DIR / "raw" / SOURCE_NAME
    try:
        if args.source is None:
            download_dataset(source)
        prepared = prepare_dataset(source, args.limit, args.seed)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Cannot prepare {source}: {exc}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / args.output.name
        temporary.write_text(json.dumps(prepared, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    print(f"{len(prepared['questions'])} questions, {len(prepared['documents'])} paragraphs -> {args.output}")


if __name__ == "__main__":
    main()
