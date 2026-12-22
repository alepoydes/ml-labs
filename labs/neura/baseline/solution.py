import json
from random import Random


class Solution:
    def __init__(self, artifact_dir, config, seed, *, device):
        counts = json.loads((artifact_dir / "model.json").read_text(encoding="utf-8"))
        self.letters = {key: (list(row), list(row.values())) for key, row in counts.items()}

    def word(self, rng):
        word = ""
        for _ in range(20):
            choices, weights = self.letters[word[-2:]]
            letter = rng.choices(choices, weights=weights)[0]
            if not letter:
                break
            word += letter
        return word

    def sample(self, periods, seed):
        rng = Random(seed)
        sentences = []
        for _ in range(periods):
            words = [self.word(rng) for _ in range(rng.randint(3, 6))]
            sentences.append(" ".join(words) + ".")
        return " ".join(sentences)

    def generate(self, periods, seeds):
        return [self.sample(n, seed) for n, seed in zip(periods, seeds, strict=True)]
