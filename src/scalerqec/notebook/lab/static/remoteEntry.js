// The bar below a notebook in JupyterLab and Notebook 7. See ../../front.py for the other end.
//
// Written by hand, without a build: the last lines are the container that JupyterLab expects from
// Module Federation. It sends nothing anywhere but to the kernel of its notebook.
(() => {
  "use strict";
  const TARGET = "scalerqec:notebook";
  const LOAD = "get_ipython().run_line_magic('load_ext', 'scalerqec')";
  const MISSING = 'This kernel has no scalerqec with its extra for notebooks: %pip install "scalerqec[notebook]"';
  const LETTERS = 60000; // of one output, for the agent

  const STYLE = `
    .sq-bar { flex: none; font: var(--jp-ui-font-size1) var(--jp-ui-font-family); color: var(--jp-ui-font-color1);
      background: var(--jp-layout-color1); border-top: 1px solid var(--jp-border-color2); padding: 8px 12px; overflow: auto; }
    .sq-bar [hidden] { display: none !important; }
    .sq-row { display: flex; gap: 8px; align-items: center; }
    .sq-row + .sq-row { margin-top: 6px; }
    .sq-bar textarea { flex: 1; resize: none; font: inherit; font-size: var(--jp-ui-font-size2); line-height: 1.4; padding: 6px 8px; box-sizing: border-box;
      color: inherit; background: var(--jp-layout-color0); border: 1px solid var(--jp-border-color1); border-radius: 4px; }
    .sq-bar textarea:focus { outline: 2px solid var(--jp-brand-color1); outline-offset: -1px; }
    .sq-bar button, .sq-bar select { font: inherit; color: inherit; background: var(--jp-layout-color2); border: 1px solid var(--jp-border-color1);
      border-radius: 4px; padding: 5px 10px; cursor: pointer; }
    .sq-bar button:focus-visible { outline: 2px solid var(--jp-brand-color1); }
    .sq-bar button.sq-first { color: var(--jp-ui-inverse-font-color1); background: var(--jp-brand-color1); border-color: transparent; }
    .sq-bar button.sq-stop { color: white; background: var(--jp-error-color1); border-color: transparent; }
    .sq-bar button.sq-wish { text-align: left; background: none; border-style: dashed; }
    .sq-wishes { flex-wrap: wrap; }
    .sq-says { flex: 1; color: var(--jp-ui-font-color2); overflow-wrap: anywhere; }
    .sq-says.sq-error { color: var(--jp-error-color1); }
    .sq-says.sq-asks { color: var(--jp-ui-font-color1); font-weight: 600; }
    .sq-bar label { display: flex; gap: 4px; align-items: center; color: var(--jp-ui-font-color2); white-space: nowrap; }
    .sq-now { box-shadow: inset 3px 0 var(--jp-brand-color1); }`;

  const sleep = time => new Promise(done => setTimeout(done, time));

  const make = (name, { className = "", ...rest } = {}, ...inside) => {
    const made = Object.assign(document.createElement(name), rest);
    if (className) made.className = className;
    made.append(...inside);
    return made;
  };

  const whole = text => (Array.isArray(text) ? text.join("") : String(text ?? ""));
  const short = text => {
    const all = whole(text), half = LETTERS / 2;
    return all.length <= LETTERS ? all : `${all.slice(0, half)}\n... [left out] ...\n${all.slice(-half)}`;
  };

  // An output for the agent: texts, and only the names of what is large.
  const slim = output => {
    if (output.output_type === "stream") return { ...output, text: short(output.text) };
    if (output.output_type === "error") return output;
    const data = {};
    for (const kind of ["text/plain", "text/markdown"]) if (output.data[kind]) data[kind] = short(output.data[kind]);
    for (const kind of ["text/html", "image/png"]) if (output.data[kind]) data[kind] = "";
    return { output_type: output.output_type, data };
  };

  // The bar of one notebook, and what the agent does on this page.
  class Bar {
    constructor(panel, { NotebookActions, Widget }) {
      Object.assign(this, { panel, NotebookActions, comm: null, working: false, running: false, stopped: false, question: "", last: "", home: "", place: 0, cell: null, confirmed: null });
      this.widget = new Widget({ node: this.build() });
      this.widget.addClass("sq-bar");
      this.widget.hide();
      panel.layout.addWidget(this.widget);
      // the layout of a panel asks for the height of its parts
      new ResizeObserver(() => {
        this.widget.node.style.minHeight = `${this.widget.node.firstChild.offsetHeight + 17}px`;
        panel.fit();
      }).observe(this.widget.node.firstChild);
      const connect = () => void this.connect();
      panel.sessionContext.kernelChanged.connect(connect);
      panel.sessionContext.statusChanged.connect((_, status) => {
        if (/restarting|dead|terminating/.test(status)) this.lost();
      });
      void panel.sessionContext.ready.then(connect);
    }

    get book() { return this.panel.content; }
    get kernel() { return this.panel.sessionContext.session?.kernel; }
    get me() { return this.kernel?.clientId; }

    // What one sees

    build() {
      const button = (text, className, onclick, rest) => make("button", { type: "button", textContent: text, className, onclick, ...rest });
      this.wish = make("textarea", { rows: 1, placeholder: "What do you want to know?", ariaLabel: "Your question to the agent" });
      this.wish.addEventListener("keydown", event => {
        event.stopPropagation(); // these are no shortcuts of the notebook
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
          event.preventDefault();
          void this.ask(this.wish.value);
        } else if (event.key === "Escape") this.book.activate();
      });
      this.wish.addEventListener("input", () => this.grow());
      this.go = button("Ask", "sq-first", () => void this.ask(this.wish.value));
      this.halt = button("Stop", "sq-stop", () => void this.stop(), { hidden: true });
      this.agents = make("select", { title: "Which agent", hidden: true });
      this.confirm = make("input", { type: "checkbox" });
      this.says = make("span", { className: "sq-says", role: "status" });
      this.yes = button("Run it", "sq-first", () => this.confirmed?.(true), { hidden: true });
      this.no = button("Do not run it", "", () => this.confirmed?.(false), { hidden: true });
      this.wishes = make("div", { className: "sq-row sq-wishes", hidden: true });
      const close = button("×", "", () => this.widget.hide(), { title: "Hide this bar", ariaLabel: "Hide this bar" });
      const fresh = button("New", "", () => this.restart(), { title: "Begin a new conversation" });
      const asks = make("label", { title: "The agent waits for you before each of its cells" }, this.confirm, "ask before each cell");
      return make("div", {}, make("div", {},
        this.wishes,
        make("div", { className: "sq-row" }, this.wish, this.go, this.halt),
        make("div", { className: "sq-row" }, this.says, this.yes, this.no, asks, this.agents, fresh, close)));
    }

    grow() {
      this.wish.style.height = "auto";
      this.wish.style.height = `${Math.min(this.wish.scrollHeight + 2, 160)}px`;
    }

    say(text, error = false) {
      this.says.textContent = text;
      this.says.classList.toggle("sq-error", error);
    }

    busy(working) {
      this.working = working;
      this.go.hidden = working;
      this.halt.hidden = !working;
      if (working) this.wishes.hidden = true;
      else this.mark(null);
    }

    mark(cell) {
      this.cell?.removeClass("sq-now");
      this.cell = cell;
      cell?.addClass("sq-now");
    }

    async open() {
      this.widget.show();
      this.wish.focus();
      if (!(await this.load())) this.say(MISSING, true);
    }

    // The way to the kernel

    async connect() {
      const kernel = this.kernel;
      if (!kernel) return;
      kernel.registerCommTarget(TARGET, comm => this.attach(comm));
      // the kernel may have the extension from before this page was loaded
      const found = await kernel.requestCommInfo({ target_name: TARGET }).catch(() => null);
      const [id] = Object.keys(found?.content.comms ?? {});
      if (id && !this.comm) this.attach(kernel.createComm(TARGET, id));
    }

    attach(comm) {
      this.comm = comm;
      // It must not return a promise: the connection waits for it before the next message, and so
      // the cell of the agent would never end.
      comm.onMsg = message => {
        const data = message.content.data;
        if (data.page === this.me) void this.answer(data);
      };
      comm.onClose = () => this.lost();
      this.tell({ hello: true });
      this.widget.show();
    }

    tell(data) { this.comm?.send({ page: this.me, ...data }); }

    async load() {
      if (this.comm && !this.comm.isDisposed) return true;
      await this.panel.sessionContext.ready;
      const reply = await this.kernel?.requestExecute({ code: LOAD, silent: true, store_history: false, stop_on_error: false }).done;
      for (let i = 0; reply?.content.status === "ok" && i < 50 && !this.comm; i++) await sleep(100);
      return !!this.comm;
    }

    lost() {
      this.comm = null;
      this.confirmed?.(false);
      if (this.working) this.say("The kernel was stopped, and with it the agent.", true);
      this.busy(false);
    }

    async answer({ do: what, number, ...data }) {
      let found;
      try {
        found = (await this[`do_${what}`](data)) ?? {};
      } catch (error) {
        found = { error: String(error?.message ?? error) };
      }
      if (number) this.tell({ number, ...found });
    }

    // What the user does

    async ask(wish) {
      if (this.working || !wish.trim()) return;
      this.busy(true);
      this.say(this.kernel?.status === "busy" ? "The kernel is busy. Your question waits." : "Starting ...");
      if (!(await this.load())) {
        this.busy(false);
        this.say(MISSING, true);
        return;
      }
      const options = { confirm: this.confirm.checked, new: !!this.fresh };
      if (this.agents.value && this.agents.value !== this.agent) options.agent = this.agent = this.agents.value;
      this.fresh = this.stopped = false;
      this.wish.value = "";
      this.grow();
      this.tell({ ask: wish.trim(), options });
    }

    async stop() {
      this.say("Stopping ...");
      this.confirmed?.(false);
      this.stopped = true;
      this.tell({ stop: true });
      // a kernel that hears this only after the cell must be interrupted from here
      await sleep(500);
      if (this.working && this.running) await this.kernel.interrupt();
      // an interrupt that comes while the kernel reads the message makes it forget the message
      while (this.working && this.stopped && !this.running) {
        this.tell({ stop: true });
        await sleep(500);
      }
    }

    restart() {
      this.fresh = true;
      this.wishes.hidden = this.working || !this.wishes.childElementCount;
      this.say("The next question begins a new conversation.");
      this.wish.focus();
    }

    // What the kernel wants

    find(id) {
      const place = this.book.widgets.findIndex(cell => cell.model.id === id);
      if (place < 0) throw new Error("this cell was deleted");
      return place;
    }

    insert(kind, source) {
      const model = this.book.model.sharedModel;
      const before = this.book.widgets.findIndex(cell => cell.model.id === this.last);
      const place = before < 0 ? model.cells.length : before + 1;
      const follow = this.follows(this.book.widgets[before]);
      model.insertCell(place, { cell_type: kind, source, metadata: { scalerqec: { question: this.question } } });
      const cell = this.book.widgets[place];
      if (kind === "markdown") cell.rendered = true;
      this.last = cell.model.id;
      if (follow) void this.show(cell);
      return cell;
    }

    // The part of the page in which the cells move.
    get view() { return this.book.node.querySelector(".jp-WindowedPanel-outer") ?? this.book.node; }

    sees(cell) {
      const view = this.view.getBoundingClientRect(), box = cell?.node.getBoundingClientRect();
      return box?.height > 0 && box.bottom > view.top && box.top < view.bottom;
    }

    // Whether the user follows the agent: this cell can be seen, or nobody has scrolled since the agent did.
    // Otherwise the user is elsewhere in the notebook, and stays there.
    follows(cell) { return this.sees(cell) || Math.abs(this.view.scrollTop - this.place) < 5; }

    // Moves all of a cell or of its output into view, or its beginning if it is too long.
    async show(cell, part = cell.node) {
      if (!this.sees(cell)) await this.book.scrollToItem(this.book.widgets.indexOf(cell), "auto").catch(() => {});
      this.place = this.view.scrollTop;
      for (const time of [50, 400]) { // it is drawn in the meantime
        await sleep(time);
        if (!this.follows(cell)) return;
        part.scrollIntoView({ block: part.offsetHeight > this.view.offsetHeight ? "start" : "nearest" });
        this.place = this.view.scrollTop;
      }
    }

    do_welcome({ agents, examples, confirm }) {
      this.confirm.checked = confirm;
      const names = Object.keys(agents);
      this.agents.replaceChildren(...names.map(value => make("option", { value, textContent: agents[value] })));
      this.agents.hidden = names.length < 2;
      if (names.includes(this.agent)) this.agents.value = this.agent;
      else this.agent = names[0];
      this.wishes.replaceChildren("For example:", ...examples.map(wish => make("button", {
        type: "button", className: "sq-wish", textContent: wish,
        onclick: () => { this.wish.value = wish; this.grow(); this.wish.focus(); }
      })));
      if (!this.working) {
        this.wishes.hidden = this.book.widgets.some(cell => cell.model.getMetadata("scalerqec"));
        this.say(names.length ? "Your agent runs its cells in this kernel, with your rights: this is no sandbox."
          : "No agent is installed: Claude Code or Codex. %ask says more.", !names.length);
      }
    }

    do_begin({ text, cell }) {
      this.busy(true);
      this.stopped = false; // it may have been asked with %%ask
      const here = this.book.activeCell;
      // below the last answer, unless the user has chosen another cell since then
      if (cell || !this.last || here?.model.id !== this.home) this.last = cell || here?.model.id;
      if (cell) {
        this.question = cell;
        const next = this.book.widgets[this.find(cell) + 1];
        const answered = next?.model.getMetadata("scalerqec")?.question === cell;
        return { answered };
      }
      // an empty cell with the cursor is not left behind
      const empty = here && !here.model.sharedModel.getSource().trim();
      const place = this.book.activeCellIndex;
      this.question = "";
      const made = this.insert("markdown", text);
      void this.show(made);
      this.question = made.model.id;
      made.model.setMetadata("scalerqec", { question: this.question });
      if (empty && here.model.type === "code") this.book.model.sharedModel.deleteCell(place);
      this.home = this.book.activeCell?.model.id;
      return { answered: false };
    }

    do_read() {
      const cells = this.book.widgets.map(cell => ({
        cell: cell.model.id,
        kind: cell.model.type,
        source: cell.model.sharedModel.getSource(),
        own: cell.model.id !== this.question && !!cell.model.getMetadata("scalerqec"),
        count: cell.model.executionCount ?? 0,
        outputs: cell.model.outputs?.toJSON().map(slim) ?? []
      }));
      return { cells };
    }

    do_add({ kind, source }) {
      return { cell: this.insert(kind, source).model.id };
    }

    do_change({ cell, source }) {
      const widget = this.book.widgets[this.find(cell)];
      widget.model.sharedModel.setSource(source);
      if (this.follows(widget)) void this.show(widget);
    }

    async do_confirm({ cell, text }) {
      const widget = this.book.widgets[this.find(cell)];
      this.mark(widget);
      void this.show(widget);
      this.question_open = true;
      this.say(`${text} Run it?`);
      this.says.classList.add("sq-asks");
      this.yes.hidden = this.no.hidden = false;
      this.widget.show();
      const yes = await new Promise(done => { this.confirmed = done; });
      this.confirmed = null;
      this.question_open = false;
      this.says.classList.remove("sq-asks");
      this.yes.hidden = this.no.hidden = true;
      return { yes };
    }

    do_give_up() { this.confirmed?.(false); }

    async do_run({ cell }) {
      const widget = this.book.widgets[this.find(cell)];
      this.mark(widget);
      // a cell of the user that is running goes first, and a stop must be able to come between
      while (this.kernel.status !== "idle" && !this.stopped) await sleep(50);
      if (this.stopped) throw new Error("stopped by you");
      this.running = true;
      // runCells also moves to the active cell, which is another one and perhaps far away
      this.book.scrollToItem = async () => {};
      const done = this.NotebookActions.runCells(this.book, [widget], this.panel.sessionContext);
      delete this.book.scrollToItem;
      const ok = await done.finally(() => { this.running = false; });
      if (this.follows(widget)) void this.show(widget, widget.outputArea.node);
      return { ok, outputs: widget.model.outputs.toJSON().map(slim) };
    }

    do_pictures({ cell }) {
      const outputs = this.book.widgets[this.find(cell)].model.outputs?.toJSON() ?? [];
      return { pictures: outputs.map(x => x.data?.["image/png"]).filter(Boolean).map(whole).slice(0, 4) };
    }

    do_status({ text }) {
      if (this.working && !this.question_open && !this.stopped) this.say(text);
    }

    do_close({ answer, error, status }) {
      this.confirmed?.(false);
      if (answer) this.insert("markdown", answer);
      const place = this.book.widgets.findIndex(cell => cell.model.id === this.last);
      if (this.follows(this.book.widgets[place])) {
        this.book.activeCellIndex = place;
        this.home = this.last;
      }
      this.busy(false);
      this.say([error, status].filter(Boolean).join(" · "), !!error);
    }
  }

  const plugin = ({ INotebookTracker, NotebookActions }, { ToolbarButton }, { Widget }) => ({
    id: "@scalerqec/notebook:plugin",
    description: "Ask your own AI agent about quantum error correction: it works in your notebook.",
    autoStart: true,
    requires: [INotebookTracker],
    activate: (app, tracker) => {
      if (!NotebookActions.runCells) return; // before JupyterLab 4.1: %%ask works inside its cell
      document.head.append(make("style", { textContent: STYLE }));
      const bars = new WeakMap();
      // the usual button and shortcut also stop an agent that thinks, when no cell is running
      app.commands.commandExecuted.connect((_, { id }) => {
        const bar = bars.get(tracker.currentWidget);
        if (id === "notebook:interrupt-kernel" && bar?.working && !bar.running) void bar.stop();
      });
      const add = panel => {
        const bar = new Bar(panel, { NotebookActions, Widget });
        bars.set(panel, bar);
        panel.toolbar.insertItem(10, "scalerqec-ask", new ToolbarButton({
          label: "Ask",
          tooltip: "Ask your own AI agent: it works in this notebook",
          onClick: () => (bar.widget.isVisible ? bar.widget.hide() : void bar.open())
        }));
      };
      tracker.forEach(add);
      tracker.widgetAdded.connect((_, panel) => add(panel));
    }
  });

  let shared;
  // A module of JupyterLab itself: the version that is loaded already, else the last one.
  const jupyter = async name => {
    const versions = Object.values(shared[name]);
    return (await (versions.find(version => version.loaded) ?? versions.at(-1)).get())();
  };

  (window._JUPYTERLAB ??= {})["@scalerqec/notebook"] = {
    init: scope => { shared = scope; },
    get: async () => {
      const modules = await Promise.all(["@jupyterlab/notebook", "@jupyterlab/apputils", "@lumino/widgets"].map(jupyter));
      return () => ({ __esModule: true, default: plugin(...modules) });
    }
  };
})();
