"""An agent without intelligence: it does the steps that are written in the question.

It takes the command line of Claude Code or of Codex, starts the MCP server that it finds there with
the client of the MCP package, calls the tools, and prints what the real program would print. The
question is a JSON list of steps:

    ["add_cell", {"code": "1 + 1"}]     any tool of the notebook
    ["say", "words on the way"]         ["print", "a line that is no JSON"]
    ["sleep", 1.5]                      ["die", 3, "why"]           the exit code and the last words
    ["question", "why?"]                what a person would ask. It is for the readers of a test
    ["answer", "{0}"]                   {0} is the result of the first tool, {-1} that of the last

If the variable FAKE_AGENT_LOG is set, all that it got is written there.
"""

import argparse
import json
import os
import re
import sys
import time
from contextlib import suppress
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters


def tell(message):
    print(json.dumps(message), flush=True)


class Claude:
    """See https://code.claude.com/docs/en/headless."""

    def __init__(self, words):
        read = argparse.ArgumentParser()
        read.add_argument("-p", action="store_true", required=True)
        for name in ("--verbose", "--restricted", "--strict-mcp-config"):
            read.add_argument(name, action="store_true", required=True)
        read.add_argument("--disable-slash-commands", action="store_true", required=True)
        read.add_argument("--output-format", choices=["stream-json"], required=True)
        read.add_argument("--tools", choices=[""], required=True)
        read.add_argument("--permission-mode", choices=["dontAsk"], required=True)
        read.add_argument("--allowedTools", choices=["mcp__notebook__*"], required=True)
        read.add_argument("--mcp-config", type=Path, required=True)
        read.add_argument("--system-prompt-file", type=Path, required=True)
        read.add_argument("--model")
        read.add_argument("--resume")
        self.options = read.parse_args(words)
        servers = json.loads(self.options.mcp_config.read_text("utf-8"))["mcpServers"]
        self.server = servers["notebook"]
        self.instructions = self.options.system_prompt_file.read_text("utf-8")
        self.conversation = self.options.resume or f"conversation-{os.getpid()}"

    def begin(self):
        servers = [{"name": "notebook", "status": "connected"}]
        tell(dict(type="system", subtype="init", session_id=self.conversation, mcp_servers=servers))

    def says(self, text):
        self._assistant({"type": "text", "text": text})

    def does(self, tool, arguments):
        self._assistant(dict(type="tool_use", name=f"mcp__notebook__{tool}", input=arguments))

    def _assistant(self, part):
        tell({"type": "assistant", "message": {"role": "assistant", "content": [part]}})

    def answer(self, text):
        self.says(text)
        tell(
            dict(
                type="result", subtype="success", is_error=False, result=text, total_cost_usd=0.0123
            )
        )


class Codex:
    """See https://learn.chatgpt.com/docs/non-interactive-mode."""

    def __init__(self, words):
        import tomllib

        read = argparse.ArgumentParser()
        read.add_argument("command", choices=["exec"])
        for name in ("--json", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check"):
            read.add_argument(name, action="store_true", required=True)
        read.add_argument("--sandbox", choices=["read-only"], required=True)
        read.add_argument("-C", type=Path, required=True)
        read.add_argument("-c", action="append", required=True)
        read.add_argument("--model")
        read.add_argument("rest", nargs="+")
        self.options = read.parse_args(words)
        settings = tomllib.loads("\n".join(self.options.c))
        self.server = settings["mcp_servers"]["notebook"]
        # Codex gives a server only few variables of its own, and those that are named here
        self.server["env"] = {name: os.environ[name] for name in self.server.pop("env_vars")}
        self.instructions, rest = "", self.options.rest
        assert rest == ["-"] or (len(rest) == 3 and rest[0] == "resume" and rest[2] == "-")
        self.conversation = rest[1] if len(rest) == 3 else f"thread-{os.getpid()}"

    def begin(self):
        tell({"type": "thread.started", "thread_id": self.conversation})
        tell({"type": "turn.started"})

    def says(self, text):
        item = {"id": "item_1", "type": "agent_message", "text": text}
        tell({"type": "item.completed", "item": item})

    def does(self, tool, arguments):
        item = dict(type="mcp_tool_call", server="notebook", tool=tool, status="in_progress")
        tell({"type": "item.started", "item": {**item, "arguments": arguments}})

    def answer(self, text):
        self.says(text)
        tell({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}})


class Plain:
    """Some other agent: ``fake_agent.py CONFIG [PROMPT]``. It prints its answer and nothing else."""

    def __init__(self, words):
        self.server = json.loads(Path(words[0]).read_text("utf-8"))["mcpServers"]["notebook"]
        self.instructions = ""
        self.prompt = Path(words[1]).read_text("utf-8") if len(words) > 1 else None

    def begin(self):
        pass

    says = does = lambda self, *_: None

    def answer(self, text):
        print(text)


async def work(agent, steps, got):
    server = StdioServerParameters(
        command=agent.server["command"],
        args=agent.server["args"],
        env={**os.environ, **agent.server.get("env", {})},
    )
    async with Client(server) as client:
        for name, *rest in steps:
            if name == "question":
                continue
            if name == "say":
                agent.says(rest[0])
            elif name == "print":
                print(rest[0], flush=True)
            elif name == "sleep":
                time.sleep(rest[0])
            elif name == "die":
                print(rest[1], file=sys.stderr, flush=True)
                os._exit(rest[0])
            elif name == "answer":
                agent.answer(re.sub(r"\{(-?\d+)\}", lambda x: got["results"][int(x[1])], rest[0]))
            else:
                agent.does(name, rest[0])
                result = await client.call_tool(name, rest[0])
                kinds = [part.type for part in result.content]
                got["results"].append("".join(getattr(x, "text", "") for x in result.content))
                got["kinds"].append([*kinds, "error"] if result.is_error else kinds)
                got["ends"].append(time.time())
                write(got)


def write(got):
    if "FAKE_AGENT_LOG" in os.environ:
        Path(os.environ["FAKE_AGENT_LOG"]).write_text(json.dumps(got), "utf-8")


def main():
    words = sys.argv[1:]
    agent = (Claude if "-p" in words else Codex if words[:1] == ["exec"] else Plain)(words)
    text = getattr(agent, "prompt", None) or sys.stdin.buffer.read().decode("utf-8")
    steps = json.loads(text.rpartition("The person asks:")[2])
    got = dict(
        words=words,
        text=text,
        instructions=agent.instructions,
        variables=sorted(os.environ),
        folder=os.getcwd(),
        files=os.listdir(),
        results=[],
        kinds=[],
        ends=[],
    )
    write(got)
    agent.begin()
    with suppress(BrokenPipeError):
        anyio.run(work, agent, steps, got)


if __name__ == "__main__":
    main()
