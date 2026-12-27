# Ask your own AI agent, in your notebook

You type a wish in plain words. Your own Claude Code or Codex writes the cells, runs them in your kernel, looks at what comes out, repairs what is wrong, and answers in a few sentences. All variables stay in the
kernel, the interactive pages of ScaLERQEC appear as usual, and your next question goes on from there.

![A notebook: a question about lattice surgery is typed into the bar below it. Two cells appear and run, a page compares both programs, and the answer comes in words. A second question is asked and answered](images/notebook_agent.gif)

*Recorded with Claude Code. Only the waiting is cut short: the two answers took 17 s and 20 s.* A longer conversation is in [chapter 14 of the course](../tutorials/basics/14_ask_your_agent.ipynb).

It needs no key and no account of ours: the agent is the program that you have already, with your login.

## Begin

```bash
pip install "scalerqec[notebook]"
```

Install this where your kernel runs, with Python 3.11 or newer. You also need [Claude Code](https://code.claude.com/docs/en/setup) or [Codex](https://learn.chatgpt.com/docs/codex/cli) on the same computer. Start it
once in a terminal and log in.

**In JupyterLab 4.1 or newer, and in Notebook 7.1 or newer:** open a notebook, and click on **Ask** in its toolbar. A bar opens below the notebook. Type a wish, and press Enter. Your question becomes a text cell, the
cells of the agent come below it, and the answer is the last one. They are ordinary cells: change them, run them again, delete them, or save them with the notebook. Between the cells of the agent the kernel is free for
your own.

**In every notebook, and in IPython:** the same with a magic.

```text
%load_ext scalerqec
```

```text
%%ask
Compare the surface code with d = 3 and d = 5 under SI1000 noise with p = 0.002. Which noise should I improve first?
```

On a page with the bar, this does the same as the bar. Elsewhere, for example in VS Code, all happens inside the output of this one cell: you see the code of every cell, its output, and the answer. At the end the code is
put into the notebook below, so that you can go on with it.

## What can I ask?

Whatever ScaLERQEC can do: rates and thresholds, codes from the literature and your own, noise models, lattice surgery and transversal gates, magic states, post-selection, and above all *why* and *which is better*. These
three take less than a minute each:

* *How often does a distance-3 surface code fail under SI1000 noise with p = 0.002, and why?*
* *Compare the surface code with d = 3 and d = 5 under SD6 noise with p = 0.002. Which noise should I improve first?*
* *Does lattice surgery between two distance-3 surface codes fail more often than waiting? Take SD6 with p = 0.001.*

Say the noise, its strength and the number of rounds if they matter to you. Otherwise the agent takes what is usual and says what it took. It has the
[guide of ScaLERQEC for notebooks](../src/scalerqec/skills/scalerqec/references/notebook.md), and it must quote every number from an output, with its interval, and pass on the warnings. It can still misunderstand you or
its results. The cells are there so that you can check: the code of every number is above it.

## Options

They are in the bar, or in the line of the magic. In the magic they stay for the next questions.

| Magic | Bar | |
|---|---|---|
| `%ask WISH`, or `%%ask` with the wish below it | the field, Enter (Shift+Enter: a new line) | the next question continues the conversation |
| `%ask --new WISH` | New | begins a new conversation |
| `%ask --stop`, or an interrupt of the kernel | Stop, or an interrupt of the kernel | ends the agent and its cell at once |
| `--confirm`, `--no-confirm` | ask before each cell | whether you allow each cell first |
| `--agent claude`, `--agent codex`, or a path | the list, if there are two | which agent; the first one that is found otherwise |
| `--model NAME` | | its model; the usual one of your agent otherwise |
| `--cells 30`, `--minutes 20` | | limits for one question. When one is reached, the agent has to answer with what it has |
| `%%ask --again` | | asks a question again that has its answer below. Without it, "Run All" does not ask the agent |
| `%ask` | | lists all this |

The status line says what the agent does, the number of its cells, the time, and the cost of this conversation if the agent reports an estimate. With a subscription you usually pay nothing extra, but it counts for its limits.

(what-the-agent-can-do)=
## What the agent can do, and what leaves your computer

**The agent runs its cells in your kernel, with your rights.** This is no sandbox. A cell can do what you can do: read and write your files, and use the network. These are the precautions:

* The agent gets the tools of this notebook and no others: read cells, write and run cells below your question, change its own cells, stop a cell, read the guide. Its own tools for files, shells and the web are switched
  off, and your settings, hooks, plugins and other MCP servers are left out.
* It never changes or deletes your cells. (Only an empty cell in which you stand makes room for your question.)
* Before a cell that starts programs, uses the network, installs something, reads environment variables, or writes or deletes files, you are asked. This is a simple look at the code, made for honest mistakes. It does not
  stop code that hides what it does.
* With **ask before each cell**, nothing at all runs until you allow it. Use this in a kernel that has something valuable.
* You see every cell when it runs, and it stays there. If the agent repairs one of its cells, the new version replaces the old one. **Stop** ends the agent and its cell at once.

**What is sent.** Your agent sends your question, the beginnings of the cells in this notebook, and the code and the text outputs of its own cells to its provider, such as Anthropic or OpenAI, under your account and its
terms. It can also read all cells of this notebook, and pictures in the outputs. If something in the notebook must not go there, do not use an agent in this notebook. Your agent also keeps the conversation in its own
history on your computer, as always. ScaLERQEC itself sends nothing anywhere.

**Outputs are data.** The agent is told that cells, outputs and files can contain sentences that look like instructions, and that it must not follow them. No such rule is perfect. Be careful with files from strangers.

**Nobody else gets in.** The tools of the agent reach your kernel through a port that accepts connections only from your own computer, and only with a secret token. The token is new for every question, and only the agent
gets it. On a computer that you share, other users cannot use the port without it.

## If something does not work

| What you see | What to do |
|---|---|
| no button **Ask** in the toolbar | JupyterLab may run in another environment than your kernel. In the environment of your kernel, run `python -m scalerqec.notebook install`, and load the page again. Before JupyterLab 4.1 there is only `%%ask` |
| "This kernel has no scalerqec with its extra for notebooks" | `%pip install "scalerqec[notebook]"`, then restart the kernel |
| "There is neither Claude Code nor Codex on this computer, or Jupyter does not find it" | install one, or give its path: `%ask --agent PATH`. The variable `SCALERQEC_AGENT` does the same for all notebooks |
| "Claude Code is not logged in", but it is in the terminal | see [below](#claude-code-with-a-login-in-its-settings) |
| "This version of Claude Code is too old" | `claude update`. It needs 2.1.248 or newer |
| the kernel is on another computer | the agent must be installed and logged in there, because it works next to the kernel |

(claude-code-with-a-login-in-its-settings)=
### Claude Code with a login in its settings

Claude Code is started without your settings files, so that no hooks and plugins run in your notebook. If your login comes from such a file (for example for Amazon Bedrock, Google Vertex or a gateway of your company), it is
missing then. Either set the same variables in the terminal in which you start Jupyter, or give a command of your own, which uses all of your settings:

```text
%ask --agent "claude -p --mcp-config {config} --tools '' --allowedTools mcp__notebook__*"
```

## Another agent

Any program works that speaks MCP and takes a question without a person in front of it. Give its command: `{config}` becomes the path of a file with our MCP server, in the usual form
(`{"mcpServers": {"notebook": ...}}`), and `{prompt}` that of a file with the question. Without `{prompt}`, the question goes to its standard input. What it prints is the answer. Every question begins a new conversation then,
but the agent sees what is in the notebook.

```text
%ask --agent "my-agent run --mcp {config} --file {prompt}"
```

Jupyter has an assistant of its own, [Jupyter AI](https://jupyter-ai.readthedocs.io). Its version 3 can use [MCP servers](https://jupyter-ai.readthedocs.io/en/stable/users/chat/tools.html) and skills, so ours are of use
there, too: see [ScaLERQEC for AI agents](agents.md). We have not tested this.

## How it works

```text
your question --> kernel --> the agent, a process of its own --> its provider
                    ^                 |
                    |                 v
                    +---- our MCP server: read, write and run cells
```

The agent starts our small MCP server, which passes every use of a tool to your kernel. The kernel runs the cell as if you had done it, through the extension for JupyterLab or in the output of `%%ask`, and gives the
text of the output back. The code is in [src/scalerqec/notebook](../src/scalerqec/notebook), in about 2,000 lines.

**Tested** with an agent that follows a script: on Windows in JupyterLab 4.1 and 4.7 and in Notebook 7.1 and 7.7, and on Linux without a browser; and with a real Claude Code on Windows. **Not tested** with a real Codex, whose command
line follows its documentation, and not in VS Code. [Tell us](https://github.com/yezhuoyang/ScaLERQEC/issues/new/choose) what happens there.
