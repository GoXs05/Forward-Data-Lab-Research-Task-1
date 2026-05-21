# Paper Retrieval Using Evidence Coverage

A minimal command-line prototype for Part 3 of the Asta/knowledge-agent report.

Given a research query, the program:

1. Uses the OpenAI API to decompose the query into evidence needs.
2. Searches Semantic Scholar for papers for each evidence need.
3. Uses the OpenAI API to rate how well each paper covers each evidence need.
4. Greedily selects a compact set of papers that maximizes evidence coverage and penalizes redundancy.
5. Writes a Markdown report plus JSON/CSV outputs.

## Setup

```bash
pip install -r requirements.txt
```

Then edit `.env`:

```text
OPENAI_API_KEY=...
```

## Run

Interactive query:

```bash
python litmap_cli.py
```

Direct query:

```bash
python litmap_cli.py --query "How can automatic knowledge agents find, verify, and synthesize academic literature?"
```

More papers per evidence need:

```bash
python litmap_cli.py --query "citation grounded generation for scientific literature synthesis" --papers-per-need 8 --max-selected 8
```

## Outputs

Each run writes to `outputs/`:

- `report.md` — human-readable evidence coverage report
- `coverage_matrix.csv` — all candidate paper coverage scores
- `run.json` — full structured data

The basic idea is that the agent optimizes a set of papers for coverage, instead of returning a standard top-k ranked list like Asta.
