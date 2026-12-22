from coursekit.labs.neura import archive


def train(data_dir, output_dir, config, seed, *, device, inputs, stage, report):
    # This example only exercises the lifecycle. Replace it with your own training code.
    _, text = next(archive(data_dir))
    word = text.split()[0].removesuffix(".")
    (output_dir / "word.txt").write_text(word, encoding="utf-8")
