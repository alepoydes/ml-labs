# The Oracle of Neura

High in the mountains of Neura stands a temple abandoned by its priests
centuries ago. Legend has it that if you lay a scroll written in the sacred
language upon its altar, the Oracle may grant you a few more months of life.
Some have won decades. One traveller is said to have won a hundred years.

The Oracle is all-knowing. It favours the wise and is easily bored.
No scroll has ever worked twice, however many copies were made of it.

When the priests vanished, the art of writing scrolls was lost. For
centuries, adventurers have combed the ruined cities of Neura for scrolls
that have never been offered at the altar. So few remain that kingdoms
have gone to war over a single one.

You have spent years collecting what the adventurers left behind. Your
archive holds a copy of every scroll ever offered to the Oracle. To a
treasure hunter, the whole collection is worthless.

Somewhere in those old scrolls lies the secret of writing new ones.

## The assignment

Train a text generator on the supplied archive. Given a length and a seed,
it must return a new scroll in the language of Neura. Your goal is to
maximise the average score awarded by the Oracle. You choose the model,
the representation of the text and the training procedure.

Submit **one runnable ZIP** containing your source code, the files produced
by training and a short description of your method. Include everything
needed to reproduce your results from the supplied data. During grading,
your generator runs **without network access** and has no access to the
training archive or your local files.

Work independently. You may discuss general methods with other students.
Do not exchange answers, generated scrolls, derived tables, solution code
or artifacts, or use another student's results to build your submission.

## What to generate

Each request specifies a sentence count $n$ and an integer seed. The possible
values of $n$ are **1, 2, 4, 8, 16, 32 and 64**. The generator must return
one string with exactly $n$ sentences. The checker counts full stops in
the returned string.

* Each word consists of one or more lowercase Cyrillic letters from the
  archive. Use lowercase even at the start of a sentence.
* Separate words with a single ASCII space. End each sentence with an ASCII
  full stop (`.`) immediately after its last word. Leave exactly one space
  between sentences.
* Start with the first letter and end with the last full stop. Include no
  line breaks. The string must be in Unicode NFC and contain at most 16,384
  code points, including spaces and full stops.

## Scoring

Your score is the arithmetic mean over **3,584 requests**, worth up to
100 points each. Every submission receives the same 512 requests at each
of the seven lengths.

A missing response, a formatting error or an incorrect sentence count
earns zero for that request. A scroll that appears in the archive or repeats
a scroll already scored in your submission also earns zero. All these
requests remain in the average.

For each remaining scroll of $n$ sentences, the score is the sum of three
components.

| Component | Points |
| --- | --- |
| Vocabulary | 10 times the fraction of word occurrences the Oracle recognises. |
| Grammar | 10 times the fraction of sentences the Oracle considers grammatically correct. |
| Meaning | $80 C / n$, where $C$ is the highest total credit for any sequence of consecutive sentences the Oracle accepts together. |

A grammatically correct sentence counts towards the grammar score even
if it earns no credit for meaning.

Each sentence can contribute at most one unit to $C$. If the Oracle accepts
no sentences, $C = 0$. For example, a scroll of eight sentences with a best
sequence worth four units earns 40 points for meaning. The Oracle alone
decides which words, sentences and combinations of sentences it accepts.

The Oracle starts each submission with the archive in its memory. It reads
your scrolls in a fixed, private order independent of the order in which
your generator receives requests. Other submissions have no effect on yours.

The Oracle records each statement it recognises, even when the surrounding
text earns no credit. A statement already in memory is worth zero. The
Oracle groups new statements into categories of its own. Within each
category, the first 8,128 distinct statements are worth one unit each.
For $k > 8128$, the $k$-th distinct statement is worth $(8128/k)^2$ units.
An accepted sentence earns the average value of its statements.

Local checks verify the output format and reproducibility. Only the
instructor's evaluation assigns points.

## Prepare and read the archive

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run all commands from the directory containing `pyproject.toml`, `uv.lock`
and the numbered `step_*` launchers. On Windows use the matching `.cmd`
launchers. To download and verify the Neura archive, run

```sh
./step_0_update_resources neura
```

If you already have `neura-data.zip`, place it in the same directory and run
`./step_0_update_resources neura --archive neura-data.zip`.

Open `data/neura/archive.jsonl` in a UTF-8 text editor. It contains 119,024
scrolls in shuffled order. Each line is a JSON object with two fields.

| Field | Type | Meaning |
| --- | --- | --- |
| `periods` | Integer | Number of sentences in the scroll. |
| `text` | String | Complete text of the scroll, including the final full stop. |

The newline separating records is outside the string.
`data/neura/dataset.json` lists the resource revision and counts by length.
Choose your own validation split. The Oracle remembers the entire archive,
including any scrolls you set aside.

To read the first record, run `uv run --locked python` and enter

```python
from pathlib import Path
from coursekit.labs.neura import archive

periods, text = next(archive(Path("data/neura")))
print(periods, text)
```

## Implement the generator

The `baseline` template learns to predict each letter from the previous
two. It can produce words that the Oracle does not recognise. To create a
working copy in `work/neura/my-scrolls/`, run

```sh
./step_1_new_solution neura my-scrolls --template baseline
```

For a minimal example that repeats one word, use `--template starter`
instead. Edit your working copy. Keep the [API 2](../../docs/api-v2.md)
signatures for `train` and the `Solution` constructor.

1. In `train.py`, use `archive(data_dir)` or read `data_dir / "archive.jsonl"`.
   Write every file needed for generation under `output_dir`.
2. In `solution.py`, load the saved files from `artifact_dir` in the
   `Solution` constructor.
3. Implement the following method of `Solution`.

```python
def generate(self, periods: list[int], seeds: list[int]) -> list[str]: ...
```

Each call contains 1 to 64 requests. The two lists have equal length.
Return a list in the same order, with one string for each pair
`(periods[i], seeds[i])`. For example, `generate([1, 64, 8], [47, 121, 278])`
returns three strings with 1, 64 and 8 full stops respectively.

Seeds are Python integers in $[0,2^{63})$. The grading seeds are distinct
and private. If you sample, use the seed supplied for each request.
For a fixed submission on the grading platform, the same pair must always
produce the same string, regardless of earlier calls, batch composition,
request order or process restarts.

Grading allows 30 seconds per batch and 900 seconds in total, including
loading and restarts. The [execution limits](../../docs/environment.md)
also cover memory, storage and initialisation. Separate reproducibility
checks carry no points and have their own time budget.

If your solution fails to load or fails a reproducibility check, it cannot
be graded. If `generate` raises an exception, times out or fails to return
a list of the requested length, the entire batch scores zero. A malformed
string in a correctly sized list affects only its own request.

## Train and check locally

```sh
./step_2_train work/neura/my-scrolls
./step_3_evaluate work/neura/my-scrolls
```

Step 2 trains your generator and saves its files in
`work/neura/my-scrolls/artifacts/`. Step 3 checks the output format on a
batch of 64 requests of different lengths, repeats the batch in reverse
order and sends selected requests individually in a fresh process. Open
`runs/neura/my-scrolls/evaluate/samples.jsonl` to inspect the results.
Each line gives the requested `periods`, the `seed` and the generated `text`.
The starter produces identical texts for requests of the same length,
so a warning about repeated scrolls is expected with that template.

## Submit your solution

Include the code needed to reproduce your analysis of the archive and
any tables, constants or other files derived from it. Keep helper code in
`lib/`. Replace `lib/README.md` with a short account of your method,
reproduction commands, validation split, resource use and one failure
you investigated. Complete the [AI-use declaration](../../docs/ai-use.md)
in `submission.toml`.

If you change your Python code or `config.toml`, repeat steps 2 and 3.
Then package the solution.

```sh
./step_4_pack work/neura/my-scrolls
```

Run `./step_5_check_submission` followed by the ZIP path printed by step 4.
It repeats the checks on a fresh extraction. The local tools run code with
your own permissions, so check only trusted archives. Submit the checked ZIP.
See the [submission format](../../docs/submissions.md) for file and size limits.
