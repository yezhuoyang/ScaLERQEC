# ScaLERQEC for AI agents

An AI agent can use ScaLERQEC as a test bench for quantum error correction: it proposes a design, measures it, reads why it fails, changes it, and tests whether
the change helps. To let your own agent work inside your Jupyter notebook, read [Ask your own AI agent](notebook_agent.md).
For an agent in its own window, there are three ways in, with the same functions and the same answers behind them:

| Way | For |
|---|---|
| the command line, `scalerqec ...` | every agent that can run commands; scripts and pipelines |
| the MCP server, `scalerqec serve` | agents in a chat program or an editor, with tools instead of commands |
| the skill, `scalerqec skill` | teaches an agent the workflow, how to read the answers, and which mistakes to avoid |

```bash
pip install "scalerqec[mcp]"
```

The command line and the skill need no extra: `pip install scalerqec`. The server needs Python 3.11 or newer.

## Claude Code

```bash
scalerqec skill --install .claude/skills
claude mcp add scalerqec -- scalerqec serve
```

The first line copies the skill into this project (`~/.claude/skills` is for all projects). The second one adds the server, and is not needed: with the skill alone, Claude uses
the command line. Then ask for what you want, for example: *"Which noise source of the bicycle code [[72,12,6]] should we improve first, for SI1000 at p = 0.002?"*

## Codex

```bash
codex mcp add scalerqec -- scalerqec serve
```

Codex keeps this in `~/.codex/config.toml`. The server has the texts of the skill as well, in the tool `guide`.

## Any other MCP client

The server speaks MCP over the standard input and output. Most clients have a file with their servers, such as `claude_desktop_config.json` or `.cursor/mcp.json`:

```json
{"mcpServers": {"scalerqec": {"command": "scalerqec", "args": ["serve"]}}}
```

If the client does not find the command, give its whole path: `where scalerqec` (Windows) or `which scalerqec` prints it. VS Code has `servers` in place of `mcpServers` in `.vscode/mcp.json`.

| Tool | What it does |
|---|---|
| `check_circuit` | is this circuit the experiment that is meant, does it have the distance of its code, and if not, which gates are in a bad order? |
| `logical_error_rate` | how often it fails, with an error bar and a check |
| `diagnose` | why it fails: findings, error budget, patterns of faults |
| `report` | details of a diagnosis, and "what if this noise were weaker?" |
| `compare` | which design is better, and is the difference more than chance? With `why`: where it comes from |
| `sweep` | how a family of codes scales, and the size for a target |
| `threshold` | the noise below which larger codes help |
| `list_codes`, `make_circuit` | what there is, and a circuit as a file |
| `draw_diagram` | a page with [the picture](diagrams.md) of a code, a circuit with its noise, a decoder or a noise model |
| `find_proved` | what Lean has already checked: decoders, codes, circuits, error rates, theorems about papers, rules, and the Python that gives each |
| `wait_for` | the result of a long run |
| `guide` | the texts of the skill, for clients without skills |

A source can also be a circuit that uses its own results, with `IF` and `WHILE`: as a text or a file for `logical_error_rate`, `diagnose` and `compare` ([dynamic.md](dynamic.md#as-text)). The topic `dynamic` of the guide has all of it.

Every run is a process of its own, at most four at a time, and ends with the server. After 45 seconds a tool returns `"status": "running"`, and the agent asks for the result with `wait_for`. `scalerqec serve --wait 20
--folder results` changes this time and the folder for reports, which is otherwise in the folder for temporary files.

## The command line

```bash
scalerqec check "surface_code(3)" --rounds 3 --noise SD6 --p 0.001
scalerqec ler "surface_code(3)" --rounds 3 --noise SD6 --p 0.001 --json
scalerqec diagnose "surface_code(3)" --rounds 3 --noise SD6 --p 0.002 --seconds 10 --save d3.json --html d3.html
scalerqec report d3.json --what-if "readout=0.5"
scalerqec compare "surface_code(3)" "common_readout=true; name=together" --rounds 3 --noise SI1000 --p 0.002 --seconds 10
scalerqec sweep "surface_code(d)" --sizes 3,5 --p 0.001 --noise SD6 --target 1e-9 --seconds 10
scalerqec proved "matching decoder for a surface code"
scalerqec diagram "surface_code(3)" --rounds 3 --noise SI1000 --p 0.001 --html d3.html
```

`--common-readout` measures all ancillas of a code together, which SI1000 needs. `scalerqec --help` lists all commands, `scalerqec COMMAND --help` their options, and `scalerqec --version` tells the version. With `--json` the answer is an object whose fields have fixed meanings. They are described in
[fields.md](../src/scalerqec/skills/scalerqec/references/fields.md), also with `scalerqec skill fields`. The exit code is 0 if all is well, 1 if the answer is no, 2 if the input is
wrong, and 3 if the time was too short. So a test in a pipeline is one line:

```bash
scalerqec ler "surface_code(3)" --rounds 3 --noise SD6 --p 0.001 --below 0.002
```

A Python program can call the same functions, in `scalerqec.tasks`. They take plain values and return dictionaries:

```python
from scalerqec import tasks

answer = tasks.compare([{"source": "surface_code(3)"}, {"source": "surface_code(5)", "rounds": 5}], rounds=3, noise="SD6", p=0.002, seconds=10)
print(answer["verdict"])
```

## What an agent can and cannot do with it

* Codes, programs and noise models come as texts such as `surface_code(5)`. They look like Python, but they are never run as Python: only the functions of `scalerqec.codes`,
  the steps of a `Program`, `cultivate`, `distill`, `gap_below`, `more_than`, numbers and arithmetic are allowed. Everything else is refused, and so are very large sizes.
* The tools read the circuit files whose names they get, and write only results: into the folder of the server, or into the files that a command names.
* Nothing is sent anywhere.
* A wrong input gives one sentence that says what to do instead. Numbers always come with an interval, and a comparison says so if it proves nothing.
