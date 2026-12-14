# Cited Research Assistant

**English** | [Русский](README.ru.md)

[![Tests](https://github.com/tigran-martirosian/cited-research-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/tigran-martirosian/cited-research-assistant/actions/workflows/tests.yml)

Cited Research Assistant answers questions over a local document collection, shows the exact source passage behind every statement, and checks the answer's quotes, amounts, and durations against those passages in plain Python. It runs locally from the terminal or a FastAPI and React web UI.

![A saved answer in the web UI: short answer, numbered citations, and under it the passage behind each one, with a click on citation 3 opening its source](docs/demo.gif)

The recording is a saved answer from the sample corpus opened in the web UI, not a live run.

![The finished answer: a plain question, a short answer, numbered citations and the dated sources under it](docs/screenshot.png)

My own library is private and not included. The screenshot uses `sample_corpus/`, a few short documents from a made-up company (sample data).

## One question, start to finish

1. **Plan.** A planner turns the question into what the answer has to cover and a few precise fact questions.
2. **Search.** The passages come from a NotebookLM notebook that holds the documents. It's reached through an unofficial client.
3. **Answer.** The answer is written only from the library. What the model already knows doesn't count as evidence. Every citation is mapped back to the exact source text, and each passage is shown with its source and date.
4. **Check.** Plain Python compares the answer's quotes, amounts and durations with the cited passages and shows the result. The checks never rewrite the answer. They don't cover dollar figures, so a limit like 180 dollars per night isn't compared with the passage.

The passages and fact questions from earlier runs are kept in a SQLite database and reused in later ones.

There are no API keys. The models run through the Claude Code command line (`claude -p`), and it and NotebookLM use their own sign-ins. [docs/architecture.md](docs/architecture.md) follows one question through the code.

## Where the code is

- `research.py`: the pipeline's entry point. The code behind it is split by job into the `research_*.py` modules: `research_base` (settings, calls to `claude` and NotebookLM), `research_plan`, `research_search`, `research_reuse` (memory and reuse of earlier answers), `research_checks`, `research_answer` and `research_run`, which holds `research()` itself. If you only look at one part, the checks are in `research_checks.py`, starting at `citation_checks`.
- `research_memory.py`: the memory database.
- `server/` and `serve.py`: the FastAPI app. It streams progress to the browser.
- `web/`: the React and TypeScript UI, built with Vite.
- `prompts/`, `tests/`, `evals/`: one prompt per model step, the offline tests and the eval questions.

`tools/gemini_worker/worker.py` is adapted from an Apache-2.0 project (see `tools/gemini_worker/NOTICE.md`).

## Run

It's a personal tool for one user. There are no accounts and no deployment, and it listens on localhost only.

You can read the code, run the tests and build the web UI as it is. Asking a live question needs your own NotebookLM notebook and a signed-in `claude`.

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # set CRA_NOTEBOOK_ID to your notebook
python ask.py "your question"
```

Web app:

```
cd web && npm install && npm run build && cd ..
python serve.py                   # http://127.0.0.1:8765
```

## Tests and the eval run

```
pip install -r requirements-dev.txt
python -m unittest discover -s tests -t .
```

99 tests, all offline. On Windows 17 of them are skipped: 15 live tests that need a signed-in `claude`, and three that need Linux or a git checkout.

The offline tests cover the separate steps. The full path from question to answer is covered by the live tests and the eval run.

I ran the six questions in `evals/questions.json` live against the sample corpus on 2026-10-01, and 6 of 6 passed. It's one run on a small corpus, so it shows the pipeline works end to end, not how accurate it is. The scorer's table is in [docs/architecture.md](docs/architecture.md#eval-run), and the other known limits are [further down the same page](docs/architecture.md#known-limits).

## License

See [LICENSE](LICENSE).
