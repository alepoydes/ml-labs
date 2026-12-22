class Solution:
    def __init__(self, artifact_dir, config, seed, *, device):
        self.word = (artifact_dir / "word.txt").read_text(encoding="utf-8")

    def generate(self, periods, seeds):
        return [" ".join([self.word + "."] * n) for n in periods]
