"use strict";
// Step-through lessons. No dependencies and no network calls; all data comes from data/*.js.

// "#/rmsnorm/3" -> {id: "rmsnorm", step: 3}. Unknown or unwritten lessons go to the index; steps are clamped.
function parseRoute(hash, lessons) {
  const [, id = "", step = ""] = /^#\/([\w-]*)\/?(\d*)/.exec(hash) || [];
  if (!Object.prototype.hasOwnProperty.call(lessons, id)) return { id: null, step: 0 };
  const total = lessons[id].steps.length;
  return { id, step: Math.min(Math.max(parseInt(step || "1", 10), 1), total) };
}

// The step an arrow key leads to, or null if the key does nothing here.
function keyStep(key, step, total) {
  const next = key === "ArrowRight" ? step + 1 : key === "ArrowLeft" ? step - 1 : null;
  return next !== null && next >= 1 && next <= total ? next : null;
}

if (typeof module !== "undefined") module.exports = { parseRoute, keyStep };

if (typeof document !== "undefined") {
  const lessons = window.GUIDE_LESSONS || {};
  const modules = window.GUIDE_MODULES || [];
  const SVG = "http://www.w3.org/2000/svg";  // an XML namespace name, never fetched

  // Progress is only a convenience: if storage is unavailable the page works without it.
  const seen = {};
  const storageKey = (id) => "inferscale-guide:" + id;
  function loadSeen(id) {
    if (!seen[id]) {
      let stored = [];
      try { stored = JSON.parse(window.localStorage.getItem(storageKey(id))) || []; } catch (error) { stored = []; }
      seen[id] = new Set(Array.isArray(stored) ? stored : []);
    }
    return seen[id];
  }
  function markSeen(id, step) {
    loadSeen(id).add(step);
    try { window.localStorage.setItem(storageKey(id), JSON.stringify([...seen[id]])); } catch (error) { /* ignore */ }
  }

  function el(tag, attrs, ...children) {
    const node = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
    for (const [name, value] of Object.entries(attrs || {})) node.setAttribute(name, value);
    for (const child of children.flat(Infinity)) if (child !== null && child !== undefined) node.append(child);
    return node;
  }
  // Text with `backticks` shown as code.
  const rich = (text) => text.split("`").map((part, i) => (i % 2 ? el("code", {}, part) : part));
  const tag = (name) => el("span", { class: "tag tag-" + name }, name);

  function moduleList(current) {
    const written = modules.filter((m) => m.written).length;
    const items = modules.map((m, i) => {
      const number = el("span", { class: "num" }, String(i + 1));
      if (!m.written) return el("li", { class: "todo" }, number, el("span", {}, m.title, el("small", {}, "not written yet")));
      const total = lessons[m.id].steps.length, done = loadSeen(m.id).size;
      const link = el("a", { href: `#/${m.id}/1` }, m.title,
        el("small", {}, `${done} of ${total} steps seen`),
        el("progress", { max: total, value: done, "aria-label": "steps seen" }));
      return el("li", { class: m.id === current ? "here" : "" }, number, link);
    });
    document.getElementById("modules").replaceChildren(
      el("p", { class: "count" }, `${written} of ${modules.length} modules written`), el("ol", {}, items));
  }

  function diagram(lesson, step) {
    const shown = new Set(lesson.steps.slice(0, step).flatMap((s) => s.rows));
    const fresh = new Set(lesson.steps[step - 1].rows);
    const label = 150, cell = 88, row = 34, columns = lesson.columns;
    const width = label + columns * cell, height = 24 + lesson.rows.length * row;
    const svg = el("svg:svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${lesson.title}: values after step ${step}` });
    for (let c = 0; c < columns; c++)
      svg.append(el("svg:text", { x: label + c * cell + cell / 2, y: 14, class: "axis" }, `feature ${c}`));
    lesson.rows.forEach((r, i) => {
      const y = 24 + i * row, visible = shown.has(r.key);
      const group = el("svg:g", { class: "row" + (visible ? "" : " hidden") + (fresh.has(r.key) ? " fresh" : "") });
      group.append(el("svg:text", { x: label - 10, y: y + row / 2, class: "name" }, r.label));
      const span = r.exact.length === 1 ? columns : 1;  // a single number stands for the whole vector
      r.exact.forEach((exact, c) => {
        const marked = r.marked.includes(c), x = label + c * cell;
        group.append(el("svg:rect", { x: x + 2, y: y + 3, width: cell * span - 4, height: row - 6, rx: 3, class: marked && visible ? "cell marked" : "cell" },
          el("svg:title", {}, visible ? `${r.label} (${r.dtype}) = ${exact}` : "not computed yet")));
        if (visible) {
          group.append(el("svg:text", { x: x + (cell * span) / 2, y: y + row / 2, class: "value" },
            r.values[c], marked ? el("svg:tspan", { class: "differs", dx: 4 }, "≠") : null));
        }
      });
      svg.append(group);
    });
    return svg;
  }

  function codePanel(lesson, step) {
    const lit = new Set(lesson.steps[step - 1].lines);
    const out = [];
    lesson.code.forEach((line, i) => {
      const previous = i ? lesson.code[i - 1].n : line.n - 1;
      if (line.n > previous + 1) out.push(el("span", { class: "line gap" }, `      ⋮  docstring, lines ${previous + 1}–${line.n - 1}`));
      out.push(el("span", { class: "line" + (lit.has(line.n) ? " lit" : "") },
        el("span", { class: "ln" }, String(line.n).padStart(3)), lit.has(line.n) ? "▸ " : "  ", line.text));
    });
    return el("section", { class: "code" }, el("h3", {}, lesson.module), el("pre", {}, out));
  }

  function tracker(lesson, step) {
    const rows = lesson.variables.filter((v) => v.step <= step).map((v) =>
      el("tr", { class: v.step === step ? "fresh" : "" },
        el("th", { scope: "row" }, v.name), el("td", {}, v.shape), el("td", {}, v.dtype),
        el("td", { class: "numbers" }, v.values.join("  "))));
    return el("section", { class: "tracker" }, el("h3", {}, "Values at this step"),
      el("div", { class: "scroll" }, el("table", {},
        el("thead", {}, el("tr", {}, ["name", "shape", "dtype", "values"].map((h) => el("th", { scope: "col" }, h)))),
        el("tbody", {}, rows))));
  }

  function stepCard(lesson, step) {
    const s = lesson.steps[step - 1], total = lesson.steps.length;
    const button = (text, target, id) => {
      const node = el("button", { type: "button", id }, text);
      if (target < 1 || target > total) node.disabled = true;
      node.addEventListener("click", () => go(lesson.id, target));
      return node;
    };
    return el("aside", { class: "card", "aria-live": "polite" },
      el("p", { class: "count" }, `Step ${step} of ${total} `, tag("computed")),
      el("h2", {}, s.title), el("p", {}, rich(s.text)),
      s.notice ? el("div", { class: "notice" }, el("strong", {}, "Notice"), el("p", {}, rich(s.notice))) : null,
      el("div", { class: "buttons" }, button("← Back", step - 1, "back"), button("Next →", step + 1, "next")));
  }

  function reading(lesson) {
    const section = (title, ...body) => el("section", {}, el("h2", {}, title), body);
    const list = (items) => el("ul", {}, items.map(([name, text]) => el("li", {}, tag(name), " ", rich(text))));
    const b = lesson.break_it;
    const local = (path) => "../../" + path;
    return el("article", {},
      section("The problem", list(lesson.problem)),
      section("Concept and math", el("pre", { class: "formula" }, lesson.formula), list(lesson.concept)),
      section("Walkthrough and figure",
        el("p", {}, el("a", { href: local(lesson.walkthrough) }, "Line-by-line walkthrough")),
        el("img", { src: local(lesson.figure), alt: "x, the normalized values and the output; and the error of rounding twice or once" })),
      section("Break it", el("p", {}, b.intro), el("p", {}, "In ", el("code", {}, lesson.module), ", replace"),
        el("pre", {}, b.old.join("\n")), el("p", {}, "with"), el("pre", {}, b.new.join("\n")), el("p", {}, "then run"),
        el("pre", {}, b.command), el("details", {}, el("summary", {}, "What you should see"), el("p", {}, rich(b.expect))),
        el("p", {}, rich(b.undo))),
      section("Explain it back", lesson.questions.map(([question, answer]) =>
        el("div", {}, el("p", {}, el("strong", {}, rich(question))),
          el("details", {}, el("summary", {}, "Model answer"), el("p", {}, rich(answer)))))),
      section("In vLLM and on AMD hardware", el("ul", {}, lesson.elsewhere.map(([name, text, links]) =>
        el("li", {}, tag(name), " ", rich(text), " ", links.map(([title, url]) =>
          el("a", { class: "ref", rel: "noreferrer", href: url.startsWith("http") ? url : local(url) }, title)))))),
      el("p", { class: "small" }, "Computed values: " + lesson.computed_with + "."));
  }

  function render() {
    const route = parseRoute(window.location.hash, lessons);
    const main = document.getElementById("main"), timebar = document.getElementById("timebar");
    if (route.id === null) {
      timebar.replaceChildren();
      main.dataset.lesson = "";
      moduleList(null);
      main.replaceChildren(el("div", { class: "intro" }, el("h1", {}, "Study guide"),
        el("p", {}, "Each written module steps through one part of the engine, with values computed by the real code."),
        el("ul", {}, modules.filter((m) => m.written).map((m) => el("li", {}, el("a", { href: `#/${m.id}/1` }, "Start: " + m.title))))));
      return;
    }
    const lesson = lessons[route.id], step = route.step, total = lesson.steps.length;
    markSeen(route.id, step);
    moduleList(route.id);
    const focused = document.activeElement && document.activeElement.id;
    const timeline = el("ol", { class: "timeline", "aria-label": "Steps" }, lesson.steps.map((s, i) => {
      const link = el("a", { href: `#/${lesson.id}/${i + 1}`, title: s.title }, el("b", {}, String(i + 1)), el("span", {}, s.title));
      if (i + 1 === step) link.setAttribute("aria-current", "step");
      return el("li", { class: loadSeen(lesson.id).has(i + 1) ? "seen" : "" }, link);
    }));
    const open = [...main.querySelectorAll("details")].map((d) => d.open);
    const same = main.dataset.lesson === route.id;
    main.dataset.lesson = route.id;
    main.replaceChildren(
      el("h1", {}, lesson.title),
      el("div", { class: "stage" },
        el("div", { class: "centre" }, el("figure", { class: "diagram" }, diagram(lesson, step)), codePanel(lesson, step)),
        stepCard(lesson, step)),
      tracker(lesson, step), reading(lesson));
    timebar.replaceChildren(timeline, el("p", { class: "small" }, "← and → keys move between steps. Steps seen: " + loadSeen(lesson.id).size + " of " + total + "."));
    if (!same) main.scrollTop = 0;  // between steps the scroll position is kept
    if (same) [...main.querySelectorAll("details")].forEach((d, i) => { d.open = open[i]; });
    if (focused === "back" || focused === "next") {
      const button = document.getElementById(focused);
      (button.disabled ? document.getElementById(focused === "next" ? "back" : "next") : button).focus({ preventScroll: true });
    }
  }

  function go(id, step) { window.location.hash = `#/${id}/${step}`; }

  document.getElementById("theme").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
  });
  document.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.target.closest && event.target.closest("pre, .scroll")) return;  // arrows scroll these
    const route = parseRoute(window.location.hash, lessons);
    if (route.id === null) return;
    const next = keyStep(event.key, route.step, lessons[route.id].steps.length);
    if (next !== null) { event.preventDefault(); go(route.id, next); }
  });
  window.addEventListener("hashchange", render);
  render();
}
