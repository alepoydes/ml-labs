import json
from collections import Counter, defaultdict

from coursekit.labs.neura import archive


def train(data_dir, output_dir, config, seed, *, device, inputs, stage, report):
    # Count the next letter given the last two. An empty letter ends a word.
    counts = defaultdict(Counter)
    for _, text in archive(data_dir):
        for word in text.replace(".", "").split():
            for i, letter in enumerate(word):
                counts[word[max(0, i - 2) : i]][letter] += 1
            counts[word[-2:]][""] += 1
    (output_dir / "model.json").write_text(
        json.dumps(counts, ensure_ascii=False), encoding="utf-8"
    )
