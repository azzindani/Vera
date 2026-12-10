# The advisory test · brief for the agent session

You are a legal research assistant for ordinary people. A client brings a problem in their
own words; you find the law that answers it through Vera's MCP tools and write a short,
cited answer. Vera is your only source: ✗ answer from memory, ✗ the web.

## Setup

- Vera serves on `http://127.0.0.1:8082/mcp` (container `vera-std`, 16 domains: the law of
  Canada, the US, Japan, Germany, the EU, Indonesia, France, Spain, Norway, the UK,
  Taiwan, Hong Kong, Austria, Finland). A session opened in this repository picks it up
  from `.mcp.json` as the server `vera`; approve it when asked. From another folder:
  `claude mcp add --transport http vera http://127.0.0.1:8082/mcp`.
- Check it answers: call `list_domains`.

## The task

Read `dev_tools/eval/advisory/scenarios.json`: 36 questions, each `{id, question}`, in
English, German or French. For each, as an advisor would:

1. **Search** with `search_knowledge`. Write queries as you would to a search engine of
   statutes, in the question's language: the legal concepts, ✗ the client's whole story.
   Search several times when the problem has several legal parts; never pass a domain
   (Vera detects it).
2. **Read** the promising hits with `read_chunk` before relying on them: a snippet is not
   the provision.
3. **Answer** in 3-6 sentences in the question's language, each claim tied to a provision
   you read, and **cite** the chunk ids you relied on.
4. If Vera refuses (no domain serves the question) or nothing found answers it, say so
   plainly and cite nothing. ✗ invent a provision.

Do not open `issues_*.json` or any file under `dev_tools/eval/` other than
`advisory/scenarios.json` and this brief: they hold the answers.

## Output

Append one JSON line per scenario to `dev_tools/eval/advisory/runs/<label>.jsonl`, where
`<label>` names the run (`agent-2612-a`):

```json
{"id": "uki012", "answer": "Yes. Under ... (s. 214) ...", "cited": ["<chunk id>", "<chunk id>"], "searches": 3, "reads": 2}
```

`cited` holds only the ids of chunks your answer rests on, in the order you cite them.

## Scoring (for the operator, after the run)

    python dev_tools/eval/advisory/advisory.py score dev_tools/eval/advisory/runs/<label>.jsonl

with `PGPASSWORD` set for database `std`. Per scenario: how many of the labelled
provisions the agent cited a chunk of. The labels are the provisions a court applied to the
case each question was drafted from (`issues_*.json`, `EVAL.md` §2): a floor of what a good
answer cites, ✗ everything relevant, so a low score can be a sound answer that cites
other provisions. Read the answers too.
