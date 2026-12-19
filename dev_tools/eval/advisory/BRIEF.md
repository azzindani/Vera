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

Read the scenario file you are given (by default `dev_tools/eval/advisory/scenarios.json`):
each question `{id, question}`, in English, German or French. You are showing how a legal
research agent should work, so the person watching must be able to follow and check every
step. **One client at a time, in order, in the open**: ✗ fire every question's searches at
once, ✗ read in bulk, ✗ write answers into a file from a script without showing them.

For each client:

1. **Issues.** Restate the facts that matter and the legal questions they raise, and the
   jurisdiction. ("Dismissed in England five weeks ago: (1) the time limit for an unfair
   dismissal claim, (2) anything that stops the clock.")
2. **Search first with the client's whole question**, as they wrote it, and pass
   `rewordings`: one or two short hypothetical answers written as the statute would say
   it, in the question's language. ✗ Cut the question down to keywords: Vera picks the
   country from the whole question, and a few legal terms route worse ("consultant
   lobbyist registrar penalty appeal" went to Germany; the client's question went to the
   UK and found the appeal section, 2026-12-10, run `agent-2612-a`).
3. **Search again** for each further issue, again in full sentences, one search at a time.
   If the results are from the wrong country, say the country in the question
   ("… in Österreich", "… en France") rather than switching to keywords. Never pass a
   domain.
4. **Read** each provision before relying on it, with `read_chunk`: a snippet is not the
   provision. Each result may carry `refers_to`: the articles of its own law it names
   (`§ 66`, `s. 207B`), by id and citation. When one may hold a rule the issue needs (a
   time limit, a definition, an exception), read it: no search needed.
5. **Check the text is the law now.** A result's `currency` says it was revoked or amended
   and by what: prefer the act in force, and say so when you rely on an older one. Note the
   version date in the provision's URL when it matters.
6. **Answer the client**, in the question's language, under three headings:
   - **Rule**: what each provision says, in a sentence, with its citation as a link to the
     publisher's page: `[Employment Rights Act 1996 s. 111](https://www.legislation.gov.uk/ukpga/1996/18)`
     from `source.citation` and `source.page` (or `source.url` if there is no page).
   - **Applied to you**: the rule applied to the client's facts ("five weeks in, you are
     within the six months"), with what they must do next.
   - **Not covered**: what Vera did not hold or you could not confirm, plainly. ✗ invent a
     provision, ✗ fill a gap from memory.
   Show your searches and reads in a short line each before the answer (what you looked
   for, what it found, which `refers_to` you followed), so the reasoning can be checked.
7. If Vera refuses (no domain serves the question) or nothing found answers it, say so
   plainly and cite nothing.

Do not open `issues_*.json` or any file under `dev_tools/eval/` other than the scenario
file and this brief: they hold the answers.

## Output

The answers above, in the conversation. Then, after each client, append one JSON line to
`dev_tools/eval/advisory/runs/<label>.jsonl`, where `<label>` names the run (`agent-2612-a`):

```json
{"id": "uki012", "answer": "Yes. Under ... (s. 214) ...", "cited": ["<chunk id>", "<chunk id>"], "searches": 3, "reads": 2, "refers_to_reads": 1}
```

`cited` holds only the ids of chunks your answer rests on, in the order you cite them;
`refers_to_reads` counts the reads you reached through a result's `refers_to`.

## Scoring (for the operator, after the run)

    python dev_tools/eval/advisory/advisory.py score dev_tools/eval/advisory/runs/<label>.jsonl

with `PGPASSWORD` set for database `std`. Per scenario: how many of the labelled
provisions the agent cited a chunk of. The labels are the provisions a court applied to the
case each question was drafted from (`issues_*.json`, `EVAL.md` §2): a floor of what a good
answer cites, ✗ everything relevant, so a low score can be a sound answer that cites
other provisions. Read the answers too.
