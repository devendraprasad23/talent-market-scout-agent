# Talent Market Scout Agent

A human-in-the-loop AI agent, built with LangGraph and LangChain, that turns a hiring request
(a role and a location) into an evidence-backed talent market brief: how many jobs are open,
what they pay, which skills employers name, and how hard the role is to hire for.

Every number in the brief is computed in Python from real job postings. The LLM reads text and
writes wording, and its wording is checked before it is used.

## How it works

```
intake -> check_clarity --unclear--> ask_user (PAUSE) --+
              |                                          |
              +--clear---------------> plan_search <-----+
                                           |
                                      fetch_postings <---------------+
                                           |                         |
                          +----------------+----------------+        |
                    API failed        too few postings    enough     |
                  (retry unchanged)   (broaden, max 2)       |       |
                          |                 |                |       |
                          +-----------------+--> broaden ----+       |
                                                     |               |
                                                     +---------------+
                                                     v
                                  analyse -> write_brief -> brief (JSON + Markdown)
```

1. **Intake**: stores the request in a typed `AgentState`.
2. **Clarify**: an LLM classifies the request. If the role is generic ("Engineer") or the
   location is ambiguous ("Texas"), the graph pauses with `interrupt()`, shows 1 to 3 questions,
   and resumes from the same point with `Command(resume=...)`. A clear request skips the pause.
3. **Plan and fetch**: the LLM writes a search plan (title variants, location, country). The jobs
   API (Adzuna) is exposed as a LangChain `@tool` bound to the model, which chooses the tool
   arguments. Pagination and de-duplication are done in code. If fewer than 30 postings are found,
   the search is broadened (wider date window, then related titles) at most twice. If the API
   itself fails, the same search is retried without using up a broadening attempt.
4. **Analyse**: postings whose title contains all the words of the main searched title count as
   relevant (decided in Python so results are repeatable). The LLM extracts the skills each
   relevant posting names, in batches of 25. Python computes demand, salary statistics and skill counts.
5. **Brief**: Python builds the insights, confidence tags, recommendations and hiring outlook.
   The LLM writes only the summary and the one-line outlook reason. Its text is rejected, and a
   fixed template is used, if it contains a number that is not in the computed facts.

## Output

For each run the brief is saved as `output/<role>-<location>/brief.json` and `brief.md` and
printed to the terminal. It contains:

- **Summary**: 2 to 3 sentences.
- **Insights**: each with a confidence tag (High, Medium or Low) and the number of postings behind it.
- **Recommendations**: job title, salary band and skills to lead with.
- **Hiring outlook**: exactly one of Favourable, Competitive or Hard to fill, with a one-line reason.
- **Run notes**: questions asked and answers given, postings fetched, analysed and relevant, and every assumption made.

| Rule           | Value                                                                                                                                                                  |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Confidence     | High: 30 or more postings. Medium: 10 to 29. Low: fewer than 10. Skill insights are capped at Medium.                                                                  |
| Hiring outlook | Based on matching postings per 30 days: under 10 Hard to fill, 10 to 29 Favourable, 30 to 99 Competitive, 100 or more Hard to fill.                                    |
| Salary         | Only employer-stated annual pay is used. Adzuna's estimated salaries are excluded and counted in the run notes. A band is given only if at least 3 postings state pay. |

## Setup

Requires Python 3.10 or newer.

```powershell
git clone <this repository>
cd talent-market-scout-agent
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your own keys:

| Variable                          | Where to get it                                   |
| --------------------------------- | ------------------------------------------------- |
| `GOOGLE_API_KEY`                  | Google AI Studio (aistudio.google.com), free tier |
| `GEMINI_MODEL`                    | Any current Gemini model name from AI Studio      |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | developer.adzuna.com, free tier                   |

Never commit `.env`. It is listed in `.gitignore`.

## Run

```powershell
python run_cli.py
```

Enter a role and a location. If the request is ambiguous, answer the questions at the `>` prompt.
A run takes about a minute or two, depending on API speed and rate limits.

Tests (no API calls, no keys needed):

```powershell
python -m tests.test_analysis
python -m tests.test_brief
```

## Sample runs

| Folder                                     | Request                                     | Shows                                                                                |
| ------------------------------------------ | ------------------------------------------- | ------------------------------------------------------------------------------------ |
| `samples/clear-data-analyst-bangalore`     | Data Analyst, Bangalore                     | A clear request that goes straight through                                           |
| `samples/ambiguous-engineer-texas`         | Engineer, Texas (answer: Software Engineer) | The clarifying pause; the questions and answers appear in the run notes              |
| `samples/edge-underwater-welder-bangalore` | Underwater Welder, Bangalore                | An empty market: two broadening attempts, then an honest "not enough evidence" brief |

Each folder has `brief.json` and `brief.md`.

## Project layout

```
agent/state.py      typed graph state
agent/schemas.py    Pydantic models (clarity check, extraction, brief)
agent/llm.py        model setup
agent/tools.py      Adzuna jobs API as a LangChain tool, with retries
agent/nodes.py      graph nodes and the two routing functions
agent/graph.py      graph wiring, checkpointer
agent/analysis.py   all counting and statistics (pure Python)
agent/brief.py      brief construction, confidence tags, validation, Markdown
run_cli.py          command-line runner that handles the pause and resume
tests/              unit tests for the analysis and brief logic
samples/            sample briefs
```

## Known limitations

- **Short excerpts.** Adzuna returns about 500 characters of each description, so skills are
  named in only a minority of postings and skill counts understate demand. Skill insights are
  capped at Medium confidence.
- **Counts are lower bounds.** The search reads about 200 postings. When it reaches that limit
  the brief says so; the true market is larger.
- **Relevance is a title match.** It uses the main searched title chosen by the LLM, so it misses
  unusual titles for the same job.
- **Hiring outlook is a heuristic.** It uses posting volume only; no talent-supply data is used.
- **Salary assumptions.** Pay is assumed to be annual and in the currency of the country code.
  Amounts that look hourly or monthly are excluded.
- **Not fully deterministic.** The LLM chooses title variants and wording, so counts and skills
  can vary slightly between runs.
- **One source.** Only Adzuna is used, and it covers part of the market.
- **Free-tier limits.** Rate limits can slow a run; calls are retried.
- **Not built:** web UI, deployment, a second approval pause, parallel batches, long-term memory.
