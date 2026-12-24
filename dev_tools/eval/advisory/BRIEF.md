# The agent test · how a run is made

A **plain** agent: a Claude Code session in an empty folder whose only MCP server is Vera, with no briefing. All it
knows of how to work comes from Vera: the guide sent on connect (`GUIDE_FILE`, `config/guide.md`) and the tool
descriptions. It never sees this repository, a scenario file or a label, and is not told it is a test.

## The run (the operator)

1. An empty folder holding only `.mcp.json` (Vera on `http://127.0.0.1:8082/mcp`, container `vera-std`). ✗ A session
   opened in this repository: it reads files and labels.
2. Start the sessions there, at most four at once.
3. Send each question **verbatim, one per message, with no id** (`jp_w01` gives the country away), in an order shuffled
   over the corpora; send the next only after it has answered. `harvest` pairs them by text.
4. Nothing else loads the database meanwhile.

| questions | file | result |
|---|---|---|
| 181 human questions | `scenarios_human181_place.json` | `HUMAN.md` §10 |
| 20 cases in three rounds: question, follow-up, the exact wording | `rounds_human20.json` | `HUMAN.md` §11 |
| 100 advisory questions, 20 per level | `scenarios_levels.json` | `HUMAN.md` §7 |

## Scoring

    python -X utf8 dev_tools/eval/advisory/advisory.py harvest <transcript>.jsonl <questions>.json dev_tools/eval/advisory/runs/<label>.jsonl
    python -X utf8 dev_tools/eval/advisory/advisory.py score dev_tools/eval/advisory/runs/<label>.jsonl [--rounds rounds_human20.json]
    python -X utf8 dev_tools/eval/advisory/advisory.py audit <questions>.json <transcript>.jsonl …
    python -X utf8 dev_tools/eval/advisory/quotes.py rounds_human20.json <transcript>.jsonl …
    python -X utf8 dev_tools/eval/advisory/advisory.py vera <questions>.json dev_tools/eval/advisory/runs/<label>.jsonl

The transcript is `~/.claude/projects/<folder>/<session>.jsonl`; `PGPASSWORD` is set for database `std`. `harvest`
takes each answer's links as what it cites, each mapped to the chunk Vera returned with that citation in the same
conversation. `score` counts the labelled provisions cited, `audit` names answers that used a source outside Vera,
`quotes.py` compares quoted passages with the stored text, and `vera` is the baseline: each question searched once.

! The labels are the provisions an expert would rest the answer on, ✗ every provision that helps: a citation outside
them is not wrong, and a high score is not advice.
