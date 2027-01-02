# AGENTS.md

A collection of example AI agents in Python. Each example is a separate project with its own dependencies. There is nothing to install at the root.

## Layout

- `agno/`, `langgraph/`, `strands/`, `openai-sdk/voice-agents/`, `A2A/`: one folder per framework, one subfolder per example.
- Each example's `README.md` covers its setup, API keys and run command. Check the file name in the run command: `mythical_creature_designer_agent` has no `app.py`, although its README says so. `langgraph/tax-filer-agent` has no README; start with its `app.py` and `.env.example`.
- The root `README.md` links to some of the examples, not all.

## Install

From the folder of the example you are working on:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`A2A/language-learning-academy` uses uv instead: run `uv sync` in its folder.

## Checks

There are no tests, and CI runs only a CodeQL scan. The `tests/` folder that the A2A README mentions does not exist. Run these from the root. They skip untracked files, so run `git add` on new files first.

```bash
# Syntax
git ls-files -z '*.py' | xargs -0 python3 -m py_compile

# Check links (needs lychee: https://github.com/lycheeverse/lychee)
git ls-files -z '*.md' '*.MD' | xargs -0 lychee --no-progress --max-retries 2 --accept '100..=103,200..=299,403,429'
```

If the link check fails, run it on `main` too, to see whether your change caused it. It reports local addresses such as `http://127.0.0.1:2024` as errors. Running an example needs API keys, so say so if you could not run it.

## Rules

- The root README asks for `ruff`, `black` and `mypy`. There is no config for them, and the existing code does not pass `ruff check` or `black --check`. Check the files you change, and do not reformat the rest.
- Keep each example self-contained. Do not share code or requirements between examples.
- Read keys from the environment or a local `.env`, which is gitignored. Never commit one.
- A new example needs its own folder, `README.md` and `requirements.txt`, plus a link and a map entry in the root `README.md`. The root README also asks for unit tests.
