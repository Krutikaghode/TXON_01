# TXON_01 – Basic Prompting & Text Summarizer API

A small Python command line tool that takes a short article (typed in the console or read from a `.txt` file), sends it to an AI model, and returns a short summary with exactly **3 bullet-point takeaways**. The result is printed in the terminal and can also be saved to a `.txt`, `.md` or `.json` file.

It works with two providers:

| Provider | Flag | Key | Default model |
|---|---|---|---|
| Hugging Face Inference API (free tier, default) | `--provider huggingface` | `HF_TOKEN` | `Qwen/Qwen2.5-7B-Instruct` |
| OpenAI | `--provider openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |

## Example

```text
$ summarize -f examples/sample_article.txt

SUMMARY
-------
EV sales kept growing but more slowly, while battery prices fell and charging networks expanded.

KEY TAKEAWAYS
-------------
  • Higher interest rates and the end of some subsidies slowed EV sales growth.
  • Cheaper batteries let manufacturers lower prices on entry-level cars.
  • Further growth depends on affordable models and reliable highway charging.

(provider: huggingface, model: Qwen/Qwen2.5-7B-Instruct)
```

_The exact wording will vary between runs and models._

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Krutikaghode/TXON_01.git
cd TXON_01
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .                 # or: pip install -r requirements.txt
cp .env.example .env
```

Then put your key in `.env`:

- **Hugging Face:** create a free token at <https://huggingface.co/settings/tokens> (a fine-grained token with the "Make calls to Inference Providers" permission) and set `HF_TOKEN`.
- **OpenAI:** create a key at <https://platform.openai.com/api-keys> and set `OPENAI_API_KEY`.

`.env` is in `.gitignore`, so your keys stay on your machine.

## Usage

```bash
# Summarize a text file (Hugging Face by default)
summarize -f examples/sample_article.txt

# Type or paste text in the console, finish with an empty line
summarize

# Pipe text in
cat examples/sample_article.txt | summarize

# Pass text directly
summarize -t "Your short article goes here..."

# Use OpenAI instead
summarize -f examples/sample_article.txt --provider openai

# Pick another model
summarize -f examples/sample_article.txt -m meta-llama/Llama-3.1-8B-Instruct

# Save to a file (format from the extension: .txt, .md or .json)
summarize -f examples/sample_article.txt -o output/summary.md
summarize -f examples/sample_article.txt -o output/summary.json --quiet
```

If you did not install the package, run it as a module from the `src` folder instead: `PYTHONPATH=src python -m text_summarizer -f examples/sample_article.txt`.

### Options

| Option | Description |
|---|---|
| `-f, --file PATH` | Read input from a `.txt` file |
| `-t, --text TEXT` | Pass the text directly |
| _(neither)_ | Read from the console or from piped stdin |
| `-o, --output PATH` | Save the result to `.txt`, `.md` or `.json` |
| `-p, --provider` | `huggingface` (default) or `openai` |
| `-m, --model` | Override the model (also `HF_MODEL` / `OPENAI_MODEL` in `.env`) |
| `-q, --quiet` | Don't print the result when saving to a file |
| `-v, --verbose` | Show debug logging |

## How it works

1. **Input** (`io_utils.py`): text comes from `--text`, a `.txt` file, piped stdin, or interactive console input. Empty input and input over 20,000 characters are rejected, since the tool is meant for short articles.
2. **Prompts** (`prompts.py`): a **system prompt** sets the rules (use only the given text, one or two sentence summary, exactly 3 takeaways, fixed reply format). A **user prompt** wraps the article in `<text>` tags so the model can tell the instructions and the content apart.
3. **Provider** (`providers/`): both providers share one small interface (`complete(messages) -> str`), so adding another backend means adding one class.
4. **Parsing** (`parser.py`): the reply is parsed into a summary and a list of takeaways. It tolerates common variations such as bold headings or numbered bullets. If the model returns fewer than 3 takeaways, the request is retried once before failing with a clear error.
5. **Output** (`io_utils.py`): formatted for the terminal, or written as text, Markdown or JSON.

## Project structure

```text
.
├── src/text_summarizer/
│   ├── cli.py               # argument parsing and entry point
│   ├── prompts.py           # system and user prompts
│   ├── summarizer.py        # input checks, provider call, retry
│   ├── parser.py            # model reply -> Summary
│   ├── io_utils.py          # file/console input and output formatting
│   ├── models.py            # Summary dataclass
│   └── providers/           # Hugging Face and OpenAI clients
├── tests/                   # unit tests, all API calls mocked
├── examples/sample_article.txt
├── .github/workflows/ci.yml
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Development

```bash
pip install -e ".[dev]"
pytest --cov=text_summarizer     # tests never call a real API
ruff check . && ruff format --check .
```

CI runs lint and tests on Python 3.10 to 3.13 for every push to `main` and every pull request.

## Troubleshooting

- **`No API key for huggingface`**: set `HF_TOKEN` in `.env`, or switch with `--provider openai`.
- **`Hugging Face request failed: ... 401/403`**: the token is missing the Inference Providers permission.
- **`Hugging Face request failed: ... 404` or model not supported**: the model is not served by any inference provider right now. Try another one with `-m`.
- **`Expected 3 takeaways but found N`**: the model ignored the format twice. Try again or use a stronger model.
