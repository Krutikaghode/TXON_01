# TXON_01 – Basic Prompting & Text Summarizer API

A small Python command line tool that takes a short article (typed in the console or read from a `.txt` file), sends it to an AI model, and returns a short summary with exactly **3 bullet-point takeaways**. The result is printed in the terminal and can also be saved to a `.txt`, `.md` or `.json` file.

It works with three providers:

| Provider | Flag | Key | Default model |
|---|---|---|---|
| Hugging Face Inference Providers (free monthly credit, default) | `--provider huggingface` | `HF_TOKEN` | `openai/gpt-oss-20b` |
| OpenAI | `--provider openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Local model on your machine (no token, no cost) | `--provider local` | none | `facebook/bart-large-cnn` |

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

(provider: huggingface, model: openai/gpt-oss-20b)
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

- **Hugging Face:** go to <https://huggingface.co/settings/tokens>, click **Create new token**, choose **Fine-grained**, tick **Make calls to Inference Providers**, and set the token as `HF_TOKEN`. A plain **Read** token is not enough and fails with `403 Forbidden`.
- **OpenAI:** create a key at <https://platform.openai.com/api-keys> and set `OPENAI_API_KEY`.

`.env` is in `.gitignore`, so your keys stay on your machine.

### Local mode (no token)

If you don't want to use a token at all, run a Hugging Face model on your own computer:

```bash
pip install -e ".[local]"        # adds transformers and torch
summarize -f examples/sample_article.txt --provider local
```

- The first run downloads `facebook/bart-large-cnn` (about 1.6 GB) into the Hugging Face cache. After that it works offline.
- On Apple Silicon Macs it uses the GPU (`mps`) automatically. Otherwise it uses the CPU, or CUDA if you have it.
- A smaller, faster alternative is `-m sshleifer/distilbart-cnn-12-6`. You can also set `LOCAL_MODEL` in `.env`.
- BART is a summarization model and does not follow prompts. Local mode summarizes the whole text for the summary, then splits the article into three parts and summarizes each one into a takeaway. Results are more extractive than the chat models, and very short texts may reuse sentences from the article.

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

# Run locally without a token
summarize -f examples/sample_article.txt --provider local

# Pick another Hugging Face model (or set HF_MODEL in .env)
summarize -f examples/sample_article.txt -m openai/gpt-oss-120b

# Let the Hugging Face router pick the fastest or cheapest provider, or name one
summarize -f examples/sample_article.txt -m openai/gpt-oss-20b:cheapest
summarize -f examples/sample_article.txt -m openai/gpt-oss-20b:groq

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
| `-p, --provider` | `huggingface` (default), `openai` or `local` |
| `-m, --model` | Override the model (also `HF_MODEL` / `OPENAI_MODEL` / `LOCAL_MODEL` in `.env`) |
| `-q, --quiet` | Don't print the result when saving to a file |
| `-v, --verbose` | Show debug logging |

## How it works

1. **Input** (`io_utils.py`): text comes from `--text`, a `.txt` file, piped stdin, or interactive console input. Empty input and input over 20,000 characters are rejected, since the tool is meant for short articles.
2. **Prompts** (`prompts.py`): a **system prompt** sets the rules (use only the given text, one or two sentence summary, exactly 3 takeaways, fixed reply format). A **user prompt** wraps the article in `<text>` tags so the model can tell the instructions and the content apart.
3. **Provider** (`providers/`): all providers share one small interface (`complete(messages) -> str`), so adding another backend means adding one class. The local provider reads the article out of the user prompt and returns its result in the same format, so the rest of the pipeline is unchanged.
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
│   └── providers/           # Hugging Face, OpenAI and local model
├── tests/                   # unit tests, API calls and models mocked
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

## Hugging Face models and providers

Hugging Face does not run most models itself. Requests go through its router to an inference provider (Groq, Together, Cerebras, Fireworks and others), and a model only works if one of the providers you have enabled serves it.

- Choose which providers you allow, and their order, at <https://huggingface.co/settings/inference-providers>.
- To see which providers serve a model, open the model page on huggingface.co and look at the **Inference Providers** panel.
- Add a suffix to the model name to control routing: `:fastest` (default), `:cheapest`, or a provider name such as `:groq` or `:together`.
- Some models (for example the Llama family) are gated: accept the license on the model page before using them.

## Troubleshooting

The tool prints a hint under the error for the common Hugging Face problems.

| Error | Cause | Fix |
|---|---|---|
| `No API key for huggingface` | `HF_TOKEN` not set | Add it to `.env`, or use `--provider local` (no token) |
| `403 Forbidden ... does not have sufficient permissions to call Inference Providers` | Token is a "Read" token | Create a fine-grained token with **Make calls to Inference Providers** |
| `401 Unauthorized` | Token is wrong or revoked | Create a new token |
| `model_not_supported ... not supported by any provider you have enabled` | None of your enabled providers serve that model | Pick another model with `-m` / `HF_MODEL`, or enable more providers in the settings page above |
| `402 Payment Required` | Free monthly credit used up | Wait for the reset, or use `--provider local` or `--provider openai` |
| `Local mode needs extra packages` | transformers/torch not installed | `pip install -e ".[local]"` |
| `Expected 3 takeaways but found N` | The model ignored the format twice | Run again or use a stronger model |
