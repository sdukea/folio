/* Folio Roadmap renderer. Content lives in data/*.json; this file only renders it.
   Routes (hash): overview, track-a|b|c, a-w2-d3 (a day), glossary, term-<slug>, qa, playbook, datasets, progress. */
(() => {
  "use strict";

  const TRACKS = ["A", "B", "C"];
  const WEEKS = 8, DAYS_PER_WEEK = 6, TOTAL_DAYS = WEEKS * DAYS_PER_WEEK;
  const TRACK_VAR = { A: "var(--ta)", B: "var(--tb)", C: "var(--tc)" };
  const STORE_KEY = "folio-roadmap-v1";
  const app = document.getElementById("app");

  const D = { overview: null, tracks: {}, glossary: null, qa: null, playbook: null, datasets: null };
  const dayIndex = new Map();   // "A-W2-D3" -> day
  const termIndex = new Map();  // slug -> term
  const ui = { week: {}, open: new Set(), qaTrack: "all", qaTopic: "", qaText: "" };

  /* ---------------- storage (always wrapped; the site works without it) ---------------- */
  let state = { v: 1, checks: {}, done: {}, start: "" };
  function loadState() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (raw) state = Object.assign(state, JSON.parse(raw));
    } catch (e) { /* storage unavailable: keep in-memory state */ }
  }
  function saveState() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (e) { /* ignore */ }
  }

  /* ---------------- helpers ---------------- */
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const slugId = (id) => id.toLowerCase();                   // A-W2-D3 -> a-w2-d3
  const idFromRoute = (r) => r.toUpperCase();
  const isDayRoute = (r) => /^[abc]-w(1[0-3]|[1-9])-d[1-6]$/.test(r);

  function md(text) {
    if (!text) return "";
    let t = String(text)
      .replace(/\[\[([a-z0-9-]+)(?:\|([^\]]+))?\]\]/g, (_, slug, label) => {
        const term = termIndex.get(slug);
        const shown = label || (term ? term.term : slug);
        if (!term) { console.warn("Unknown glossary term:", slug); return esc(shown); }
        return `<a class="term" href="#term-${slug}" title="${esc(term.def)}">${esc(shown)}</a>`;
      })
      .replace(/\[day:([ABC]-W(?:1[0-3]|[1-9])-D[1-6])\]/g, (_, id) => `<a href="#${slugId(id)}">${id}</a>`);
    let html = window.marked ? window.marked.parse(t, { gfm: true, breaks: false }) : `<p>${esc(t)}</p>`;
    html = html.replace(/<a href="(https?:[^"]+)"/g, '<a href="$1" target="_blank" rel="noopener"');
    html = html.replace(/<pre><code(?: class="language-([\w-]+)")?>([\s\S]*?)<\/code><\/pre>/g,
      (_, lang, code) => codeBlock(code, lang || "", true));
    html = html.replace(/<table>/g, '<div class="table-scroll"><table>').replace(/<\/table>/g, "</table></div>");
    return html;
  }
  const mdInline = (text) => md(text).replace(/^<p>([\s\S]*)<\/p>\s*$/, "$1");

  let codeSeq = 0;
  function codeBlock(code, label, alreadyEscaped = false) {
    const id = `code-${++codeSeq}`;
    const body = alreadyEscaped ? code : esc(code);
    return `<div class="code"><div class="code-head"><span>${esc(label || "")}</span>` +
      `<button class="copy" type="button" data-copy="${id}">Copy</button></div>` +
      `<pre id="${id}"><code>${body}</code></pre></div>`;
  }

  function toast(msg) {
    const el = document.createElement("div");
    el.className = "toast"; el.textContent = msg; el.setAttribute("role", "status");
    document.body.appendChild(el);
    setTimeout(() => el.remove(), 1800);
  }

  async function copyText(text, btn) {
    try {
      await navigator.clipboard.writeText(text);
      if (btn) { const o = btn.textContent; btn.textContent = "Copied"; setTimeout(() => (btn.textContent = o), 1200); }
      else toast("Copied");
    } catch (e) {
      toast("Copy blocked here: the text is selected, press Ctrl/Cmd+C");
    }
  }

  /* ---------------- day checklist model ---------------- */
  function dayItems(day) {
    if (day.status !== "ready") return [];
    return day.steps.map((st) => ({ key: `step:${st.key}`, grp: "", text: st.title, min: st.minutes }));
  }
  const ck = (day, key) => `${day.id}:${key}`;
  function dayProgress(day) {
    const items = dayItems(day);
    if (!items.length) return { n: 0, of: 0, pct: state.done[day.id] ? 1 : 0 };
    const n = items.filter((i) => state.checks[ck(day, i.key)]).length;
    return { n, of: items.length, pct: state.done[day.id] ? 1 : n / items.length };
  }
  const isDone = (day) => Boolean(state.done[day.id]);

  /* ---------------- "today" ---------------- */
  function todayIndex() {
    if (!state.start) return null;
    const [y, m, d] = state.start.split("-").map(Number);
    const start = new Date(y, m - 1, d);
    const now = new Date(); now.setHours(0, 0, 0, 0);
    if (now < start) return { before: Math.round((start - now) / 86400000) };
    let n = -1;
    for (let t = new Date(start); t <= now; t.setDate(t.getDate() + 1)) if (t.getDay() !== 0) n++;
    if (now.getDay() === 0) return { sunday: true, n: Math.min(n, TOTAL_DAYS - 1) };
    if (n >= TOTAL_DAYS) return { after: true };
    return { n };
  }
  function todayWD() {
    const t = todayIndex();
    if (!t || t.n == null) return null;
    return { week: Math.floor(t.n / DAYS_PER_WEEK) + 1, day: (t.n % DAYS_PER_WEEK) + 1, sunday: !!t.sunday };
  }
  const isToday = (day) => { const t = todayWD(); return t && !t.sunday && t.week === day.week && t.day === day.day; };

  /* ---------------- block table ---------------- */
  function blockTable(track, interactive = true) {
    const days = D.tracks[track].days;
    let html = `<div class="block-table" style="--track:${TRACK_VAR[track]}"><div class="blocks">`;
    for (let w = 1; w <= WEEKS; w++) {
      html += `<div class="week-block">`;
      for (const day of days.filter((d) => d.week === w)) {
        const p = dayProgress(day);
        const cls = ["cell", isDone(day) ? "done" : p.n > 0 ? "partial" : "", isToday(day) ? "today" : "", day.status === "ready" ? "ready" : ""].join(" ");
        const label = `${day.id} · ${day.title}${isDone(day) ? " (done)" : ""}`;
        html += interactive
          ? `<a class="${cls}" href="#${slugId(day.id)}" title="${esc(label)}" aria-label="${esc(label)}"></a>`
          : `<span class="${cls}" title="${esc(label)}"></span>`;
      }
      html += `</div>`;
    }
    html += `</div><div class="block-labels" aria-hidden="true">${Array.from({ length: WEEKS }, (_, i) => `<span>${i + 1}</span>`).join("")}</div></div>`;
    return html;
  }
  const legend = () => `<div class="legend"><span><i></i>Not started</span><span><i style="background:color-mix(in srgb,var(--ta) 30%,var(--surface))"></i>In progress</span><span><i style="background:var(--ta);border-color:var(--ta)"></i>Done</span><span><i style="outline:2px solid var(--ink);outline-offset:1px"></i>Today</span><span>Each square is a day; each 3×2 block is a week, like KV-cache blocks in Folio's paged pool.</span></div>`;

  function trackStats(track) {
    const days = D.tracks[track].days;
    const done = days.filter(isDone).length;
    const ready = days.filter((d) => d.status === "ready").length;
    const pct = days.reduce((s, d) => s + dayProgress(d).pct, 0) / days.length;
    return { done, ready, pct, hoursUsed: done, hoursLeft: TOTAL_DAYS - done };
  }

  /* ---------------- pages ---------------- */
  function startDateControl() {
    const t = todayIndex();
    const wd = todayWD();
    let status = "Set the team's start date once to get a Today button on every track.";
    if (t && t.before != null) status = `The roadmap starts in ${t.before} day${t.before === 1 ? "" : "s"}.`;
    else if (t && t.after) status = "All 8 weeks are behind you.";
    else if (wd && wd.sunday) status = `It's Sunday: rest day. Next up: Week ${wd.week} Day ${Math.min(wd.day + 1, 6)}.`;
    else if (wd) status = `Today is Week ${wd.week}, Day ${wd.day}${wd.day === 6 ? " (integration day)" : ""}.`;
    return `<div class="row"><label for="start-date" class="small muted">Team start date</label>
      <input type="date" id="start-date" value="${esc(state.start)}">
      <span class="small">${esc(status)}</span></div>`;
  }

  function renderOverview() {
    const o = D.overview;
    let html = `<div class="page-head"><span class="eyebrow">The Project Bible</span><h1>${esc(o.title)}</h1><p class="lede">${esc(o.tagline)}</p></div>`;
    html += `<section class="panel stack" aria-labelledby="team-h"><div class="row" style="justify-content:space-between"><h2 id="team-h" style="font-size:1.15rem">Team progress <span class="muted small" style="font-weight:400">(this browser)</span></h2></div>`;
    for (const t of TRACKS) {
      const s = trackStats(t);
      html += `<div class="track-row" style="--track:${TRACK_VAR[t]}"><a class="label" href="#track-${t.toLowerCase()}">Track ${t}<span>${s.done}/${TOTAL_DAYS} days · ${s.hoursUsed} h of ${TOTAL_DAYS}</span></a>${blockTable(t)}</div>`;
    }
    html += legend() + startDateControl() + `</section>`;
    html += `<nav class="section" aria-label="Contents"><h2>Contents</h2><ul class="toc">` +
      o.sections.map((s) => `<li><a href="#overview" data-scroll="sec-${s.id}" class="${s.status === "ready" ? "" : "pl"}">${esc(s.title)}</a></li>`).join("") + `</ul></nav>`;
    for (const s of o.sections) {
      html += `<section class="section ${s.status}" id="sec-${s.id}"><h2>${esc(s.title)}</h2>`;
      if (s.status === "ready") {
        if (s.md) html += `<div class="prose">${md(s.md)}</div>`;
        if (s.svg) html += `<div class="diagram">${s.svg}</div>`;
      } else {
        html += `<p class="muted">${esc(s.summary || "")} <em>Written in Stage 3.</em></p>`;
      }
      html += `</section>`;
    }
    app.innerHTML = html;
  }

  function renderTrack(track, focusDayId) {
    const T = D.tracks[track];
    const wd = todayWD();
    if (focusDayId) ui.week[track] = dayIndex.get(focusDayId).week;
    if (!ui.week[track]) ui.week[track] = wd && !wd.sunday ? wd.week : (wd ? wd.week : 1);
    const week = ui.week[track];
    const s = trackStats(track);
    const wmeta = (T.weeks || []).find((w) => w.week === week);
    let html = `<div style="--track:${TRACK_VAR[track]}">`;
    html += `<div class="page-head"><span class="eyebrow">Track ${track} · ${esc(T.owns.join(" · "))}</span><h1>${esc(T.name)}</h1><p class="lede">${esc(T.summary)}</p></div>`;
    html += `<section class="panel stack"><div class="stats">
      <div class="stat"><b>${s.done}<span class="muted" style="font-size:1rem"> / ${TOTAL_DAYS}</span></b><span>days complete</span></div>
      <div class="stat"><b>${s.hoursUsed} h</b><span>used of ${TOTAL_DAYS} h · ${s.hoursLeft} h left</span></div>
      <div class="stat"><b>${Math.round(s.pct * 100)}%</b><span>of all checkboxes</span></div>
      <div class="stat"><b>${s.ready}</b><span>days with full content</span></div></div>
      <div class="bar" aria-hidden="true"><i style="width:${(s.pct * 100).toFixed(1)}%"></i></div>
      ${blockTable(track)}${legend()}</section>`;
    html += `<section class="stack" style="margin-top:24px"><div class="row" style="justify-content:space-between">
      <div class="chips" role="group" aria-label="Week">${Array.from({ length: WEEKS }, (_, i) => {
        const w = i + 1;
        return `<button type="button" class="chip ${wd && wd.week === w ? "has-today" : ""}" aria-pressed="${w === week}" data-week="${w}">W${w}</button>`;
      }).join("")}</div>
      <div class="row">${state.start ? `<button class="btn" type="button" data-today="${track}">Today</button>` : `<a class="btn" href="#overview" data-scroll="start-date" style="text-decoration:none;color:inherit">Set start date</a>`}</div></div>`;
    if (wmeta) html += `<div><h2 style="font-size:1.3rem">Week ${week}: ${esc(wmeta.theme)}</h2><p class="muted small" style="margin:4px 0 0">Milestone: ${mdInline(wmeta.milestone)}</p></div>`;
    html += `<div>${T.days.filter((d) => d.week === week).map(renderDayCard).join("")}</div></section></div>`;
    app.innerHTML = html;
  }

  function tierBadge(tier) { return `<span class="badge ${tier.toLowerCase()}">${tier}</span>`; }

  function renderDayCard(day) {
    const p = dayProgress(day);
    const open = ui.open.has(day.id);
    const ready = day.status === "ready";
    const time = day.time ? `${day.time.learn_min} min learn · ${day.time.build_min} min build` : "60 min";
    const cls = ["day", isToday(day) ? "is-today" : "", isDone(day) ? "is-done" : ""].join(" ");
    let html = `<article class="${cls}" id="card-${slugId(day.id)}" style="--track:${TRACK_VAR[day.track]}">
      <button class="day-summary" type="button" aria-expanded="${open}" data-toggle="${day.id}">
        <span class="day-id">${day.id}</span>
        <span><span class="day-title">${mdInline(day.title)}</span>
          <span class="day-meta">${tierBadge(day.tier)}${day.kind === "integration" ? '<span class="badge">Integration</span>' : ""}${isToday(day) ? '<span class="badge today">Today</span>' : ""}${ready ? "" : '<span class="badge planned">Outline</span>'}<span>${time}</span></span></span>
        <span class="day-right"><span class="bar" aria-hidden="true"><i style="width:${(p.pct * 100).toFixed(0)}%"></i></span><span class="pct">${ready ? `${p.n}/${p.of}` : isDone(day) ? "done" : "—"}</span></span>
      </button>`;
    if (open) html += ready ? `<div class="day-body">${renderDayBody(day)}</div>` : `<div class="planned-note">This day is outlined in the plan. Its full content (explainer, resource, tasks, tests, git steps, questions) is written in Stage 4.</div>`;
    return html + `</article>`;
  }

  const renderDayBody = (day) => renderDayV2(day);

  /* ---------------- day format 2: one linear flow ---------------- */
  const BOTH = "terminal · Mac, or Git Bash on Windows";
  function cmdBlocks(c) {
    if (!c.cmd) return "";
    if (!c.cmd_windows) return codeBlock(c.cmd, BOTH);
    return codeBlock(c.cmd, "terminal · Mac") + codeBlock(c.cmd_windows, `terminal · Windows (${c.shell_windows || "Git Bash"})`);
  }
  function cmdCard(n, c) {
    return `<div class="cmd"><div class="cmd-head"><span class="cmd-n">${n}</span><b>${esc(c.title)}</b></div>
      <div class="prose">${md(c.explain)}</div>
      ${cmdBlocks(c)}
      ${c.expect ? `<div class="expect"><span class="eyebrow">You should see</span><pre>${esc(c.expect)}</pre></div>` : ""}</div>`;
  }
  function fileBlock(f, fi, nFiles) {
    if (f.action === "generate") {  // a chart or data file made by a command, not typed
      return `<div class="file"><div class="file-head"><span class="eyebrow">File ${fi + 1} of ${nFiles} · generated</span><code class="file-path">${esc(f.path)}</code></div>
        <p class="file-purpose">${mdInline(f.purpose)}</p>${codeBlock(f.generated_by, BOTH)}</div>`;
    }
    const action = f.action === "create" ? "new file" : "edit this file";
    let html = `<div class="file"><div class="file-head"><span class="eyebrow">File ${fi + 1} of ${nFiles} · ${action}</span><code class="file-path">${esc(f.path)}</code></div>
      <p class="file-purpose">${mdInline(f.purpose)}</p>`;
    f.chunks.forEach((c, i) => {
      html += `<div class="chunk"><h4 class="chunk-title"><span class="cmd-n">${i + 1}</span>${mdInline(c.title)}</h4>
        ${codeBlock(c.code, `${f.path} · lines ${c.lines[0]}–${c.lines[1]}`)}
        <div class="prose chunk-explain"><ul>${c.explain.map((e) => `<li>${mdInline(e)}</li>`).join("")}</ul></div></div>`;
    });
    html += `<details class="reveal"><summary>The whole file, ready to copy</summary><div class="inner">${codeBlock(f.full.replace(/\n$/, ""), f.path)}</div></details></div>`;
    return html;
  }
  function stepBox(day, n, st, body) {
    const key = ck(day, `step:${st.key}`);
    const id = `cb-${key.replace(/[^a-zA-Z0-9]/g, "-")}`;
    return `<section class="step${state.checks[key] ? " is-done" : ""}" id="step-${st.key}"><div class="step-head">
      <label class="step-tick" for="${id}"><input type="checkbox" id="${id}" data-check="${esc(key)}" data-day="${day._key || day.id}" ${state.checks[key] ? "checked" : ""}><span class="sr-only">Mark step done</span></label>
      <h3><span class="eyebrow">Step ${n}</span>${esc(st.title)}</h3>${st.minutes ? `<span class="mins">${st.minutes} min</span>` : ""}</div>
      <div class="step-body">${body}</div></section>`;
  }
  function renderDayV2(day) {
    const learnMin = day.time.learn_min, buildMin = day.time.build_min;
    let html = `<div class="goal"><span class="eyebrow">Today's goal</span><p>${mdInline(day.goal)}</p>
      <div class="split" aria-hidden="true"><span class="l" style="width:${(learnMin / 60) * 100}%"></span><span class="b" style="width:${(buildMin / 60) * 100}%"></span></div>
      <div class="split-legend"><span>Learn ${learnMin} min</span><span>Build ${buildMin} min</span></div></div>`;
    html += `<section class="before"><h3>Before you start</h3><div class="prose"><ul>${day.before.map((b) => `<li>${mdInline(b)}</li>`).join("")}</ul></div>
      <div class="cmds">${day.start.map((c, i) => cmdCard(i + 1, c)).join("")}</div></section>`;
    day.steps.forEach((st, i) => {
      let body = "";
      if (st.md) body += `<div class="prose">${md(st.md)}</div>`;
      if (st.resource) {
        const r = st.resource;
        body += `<div class="resource"><a class="resource-title" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a>
          <p class="small muted" style="margin:0">${esc(r.author)} · ${esc(r.type)} · checked ${esc(r.verified)}</p>
          <div class="prose"><p>${mdInline(r.what)}</p><p><strong>Look for:</strong></p><ul>${r.look_for.map((x) => `<li>${mdInline(x)}</li>`).join("")}</ul></div></div>`;
      }
      if (st.prep) body += `<div class="cmds">${st.prep.map((c, j) => cmdCard(j + 1, c)).join("")}</div>`;
      if (st.files) body += st.files.map((f, fi) => fileBlock(f, fi, st.files.length)).join("");
      if (st.run) body += `<div class="cmds">${st.run.map((c, j) => cmdCard(j + 1, c)).join("")}</div>`;
      if (st.commands) body += `<div class="cmds">${st.commands.map((c, j) => cmdCard(j + 1, c)).join("")}</div>`;
      if (st.after) body += `<div class="prose"><p>${mdInline(st.after)}</p></div>`;
      if (st.questions) body += `<p class="small muted" style="margin:0">Answer each one out loud before opening it.</p><div class="qa-list">${st.questions.map((c) => `<details class="reveal"><summary>${c.label ? `<span class="qa-kind">${esc(c.label)}</span>` : ""}<span>${mdInline(c.q)}</span></summary><div class="inner prose">${md(c.a)}</div></details>`).join("")}</div>`;
      html += stepBox(day, i + 1, st, body);
    });
    const items = dayItems(day);
    const allChecked = items.every((it) => state.checks[ck(day, it.key)]);
    const links = [...(day.deps.needs || []).map((d) => `needs <a href="#${slugId(d.id)}">${d.id}</a>`), ...(day.deps.unblocks || []).map((d) => `<a href="#${slugId(d.id)}">${d.id}</a> builds on this`)];
    const did = day._key || day.id, done = Boolean(state.done[did]);
    html += `<div class="done-row"><button class="btn primary" type="button" data-complete="${did}" ${allChecked || done ? "" : "disabled"}>${done ? "Completed ✓ · undo" : "Mark day complete"}</button>
      <span class="small muted">${done ? `Completed ${esc(state.done[did])}` : allChecked ? "Everything is ticked." : `Tick all ${items.length} steps to finish the day.`}</span></div>`;
    if (links.length) html += `<p class="small muted" style="margin:8px 0 0">Connections: ${links.join(" · ")}</p>`;
    return html;
  }

  function renderGlossary(focus) {
    const terms = [...D.glossary.terms].sort((a, b) => a.term.localeCompare(b.term));
    app.innerHTML = `<div class="page-head"><span class="eyebrow">${terms.length} terms</span><h1>Glossary</h1><p class="lede">Every technical term in the roadmap, in plain language. Dotted-underlined words in day cards link here.</p></div>
      <div class="term-list">${terms.map((t) => `<div class="term-item" id="term-${t.slug}"><h3>${esc(t.term)}</h3><div class="prose">${md(t.def)}</div>
      ${t.first ? `<span class="small muted">First appears in <a href="#${slugId(t.first)}">${t.first}</a>${dayIndex.get(t.first) ? ` · ${esc(dayIndex.get(t.first).title)}` : ""}</span>` : ""}</div>`).join("")}</div>`;
    if (focus) {
      const el = document.getElementById(`term-${focus}`);
      if (el) { el.scrollIntoView({ block: "start" }); el.classList.add("flash"); }
    }
  }

  function renderQA() {
    const Q = D.qa;
    const text = ui.qaText.toLowerCase();
    const list = Q.questions.filter((q) =>
      (ui.qaTrack === "all" || q.tracks.includes(ui.qaTrack) || q.tracks.includes("all")) &&
      (!ui.qaTopic || q.topic === ui.qaTopic) &&
      (!text || (q.q + " " + q.a).toLowerCase().includes(text)));
    app.innerHTML = `<div class="page-head"><span class="eyebrow">${Q.questions.length} questions</span><h1>Q&amp;A bank</h1><p class="lede">The questions every team member should be able to answer in a viva, demo or interview, including about parts they didn't build.</p></div>
      <div class="filters" style="margin-bottom:16px">
        <div class="chips" role="group" aria-label="Track">${["all", ...TRACKS].map((t) => `<button type="button" class="chip" data-qa-track="${t}" aria-pressed="${ui.qaTrack === t}">${t === "all" ? "All tracks" : `Track ${t}`}</button>`).join("")}</div>
        <select id="qa-topic" aria-label="Topic"><option value="">All topics</option>${Q.topics.map((t) => `<option ${ui.qaTopic === t ? "selected" : ""}>${esc(t)}</option>`).join("")}</select>
        <input type="search" id="qa-text" placeholder="Filter questions" value="${esc(ui.qaText)}" aria-label="Filter questions">
      </div>
      <div class="qa-list" id="qa-list">${list.map((q) => `<details class="reveal"><summary><span class="qa-kind">${esc(q.topic)}</span><span>${mdInline(q.q)}</span></summary><div class="inner"><div class="prose">${md(q.a)}</div>${q.days ? `<span class="small muted">Covered in ${q.days.map((d) => `<a href="#${slugId(d)}">${d}</a>`).join(", ")}</span>` : ""}</div></details>`).join("") || `<p class="muted">No questions match.</p>`}</div>`;
  }

  function renderSections(title, eyebrow, lede, sections) {
    app.innerHTML = `<div class="page-head"><span class="eyebrow">${esc(eyebrow)}</span><h1>${esc(title)}</h1><p class="lede">${esc(lede)}</p></div>` +
      sections.map((s) => `<section class="section ${s.status}" id="sec-${s.id}"><h2>${esc(s.title)}</h2>${s.status === "ready"
        ? `<div class="prose">${md(s.md)}</div>${(s.files || []).map((f) => codeBlock(f.code, f.path)).join("")}`
        : `<p class="muted">${esc(s.summary || "")} <em>Written in Stage 5.</em></p>`}</section>`).join("");
  }

  function renderDatasets() {
    const X = D.datasets;
    app.innerHTML = `<div class="page-head"><span class="eyebrow">${X.datasets.length} datasets · none committed</span><h1>Datasets</h1><div class="lede prose">${md(X.intro)}</div></div>
      <div class="stack">${X.datasets.map((d) => `<section class="panel stack" id="ds-${d.id}"><div class="row" style="justify-content:space-between"><h2 style="font-size:1.2rem">${esc(d.name)}</h2><span>${tierBadge(d.tier)}${d.gated ? ' <span class="badge should">Gated</span>' : ""}</span></div>
        <p style="margin:0">${esc(d.purpose)}</p>
        <dl class="kv"><dt>Source</dt><dd><a href="${esc(d.url)}" target="_blank" rel="noopener">${esc(d.url.replace("https://", ""))}</a></dd>
        ${d.size ? `<dt>Size</dt><dd>${esc(d.size)}</dd>` : ""}<dt>Fetch</dt><dd>${mdInline(d.fetch)}</dd>
        <dt>Fields</dt><dd>${d.fields.map((f) => `<code>${esc(f)}</code>`).join(" ")}</dd>
        <dt>Processed</dt><dd>${mdInline(d.processed)}</dd>
        <dt>Used on</dt><dd>${d.days.length ? d.days.map((x) => `<a href="#${slugId(x)}">${x}</a>`).join(", ") : "not used in the 8-week plan"}</dd></dl>
        ${d.stats && Object.keys(d.stats).length ? `<details class="reveal"><summary>Preprocessing stats</summary><div class="inner">${codeBlock(JSON.stringify(d.stats, null, 2), "stats.json")}</div></details>` : ""}
      </section>`).join("")}</div>`;
  }

  function renderProgress() {
    const json = JSON.stringify(state, null, 0);
    app.innerHTML = `<div class="page-head"><span class="eyebrow">Saved in this browser only</span><h1>Progress</h1><p class="lede">Your ticks are stored in this browser. To move them to another browser or device, copy them here and import them there.</p></div>
      <div class="stack">
        <section class="panel stack"><h2 style="font-size:1.15rem">Team view</h2>${TRACKS.map((t) => { const s = trackStats(t); return `<div class="track-row" style="--track:${TRACK_VAR[t]}"><a class="label" href="#track-${t.toLowerCase()}">Track ${t}<span>${Math.round(s.pct * 100)}% · ${s.done} days</span></a><div class="bar"><i style="width:${(s.pct * 100).toFixed(1)}%"></i></div></div>`; }).join("")}${startDateControl()}</section>
        <section class="panel stack"><h2 style="font-size:1.15rem">Copy progress</h2><textarea id="export-box" readonly aria-label="Progress JSON">${esc(json)}</textarea><div class="row"><button class="btn primary" type="button" id="export-copy">Copy progress</button><span class="small muted">${Object.keys(state.checks).length} ticks · ${Object.keys(state.done).length} days complete</span></div></section>
        <section class="panel stack"><h2 style="font-size:1.15rem">Import progress</h2><textarea id="import-box" placeholder="Paste progress JSON here" aria-label="Paste progress JSON"></textarea>
          <div class="row"><button class="btn primary" type="button" id="import-merge">Merge into mine</button><button class="btn" type="button" id="import-replace">Replace mine</button><span class="small muted" id="import-msg"></span></div></section>
        <section class="panel stack"><h2 style="font-size:1.15rem">Reset</h2><div class="row"><button class="btn" type="button" id="reset-1">Clear all progress…</button><button class="btn" type="button" id="reset-2" hidden>Yes, clear everything in this browser</button></div></section>
      </div>`;
  }

  /* ---------------- search ---------------- */
  let searchIndex = [];
  function buildSearch() {
    const strip = (s) => String(s || "").replace(/\[\[([a-z0-9-]+)\|?([^\]]*)\]\]/g, (_, a, b) => b || a.replace(/-/g, " ")).replace(/[`*_#>]/g, "");
    searchIndex = [];
    for (const t of TRACKS) for (const d of D.tracks[t].days) {
      searchIndex.push({ kind: d.id, title: d.title, href: `#${slugId(d.id)}`, text: strip([d.title, d.goal, ...(d.steps || []).filter((st) => st.md).map((st) => st.md)].join(" ")) });
    }
    for (const g of D.glossary.terms) searchIndex.push({ kind: "Glossary", title: g.term, href: `#term-${g.slug}`, text: strip(g.term + " " + g.def + " " + (g.aliases || []).join(" ")) });
    for (const q of D.qa.questions) searchIndex.push({ kind: `Q&A · ${q.topic}`, title: strip(q.q), href: "#qa", text: strip(q.q + " " + q.a) });
    for (const s of D.overview.sections) searchIndex.push({ kind: "Overview", title: s.title, href: "#overview", scroll: `sec-${s.id}`, text: strip(s.title + " " + (s.summary || "") + " " + (s.md || "")) });
  }
  function search(q) {
    const words = q.toLowerCase().split(/\s+/).filter(Boolean);
    if (!words.length) return [];
    const out = [];
    for (const item of searchIndex) {
      const title = item.title.toLowerCase(), text = item.text.toLowerCase(), kind = item.kind.toLowerCase();
      let score = 0;
      for (const w of words) {
        if (title.includes(w)) score += 5; else if (kind.includes(w)) score += 4; else if (text.includes(w)) score += 1; else { score = 0; break; }
      }
      if (score) {
        const pos = text.indexOf(words[0]);
        item.snip = pos >= 0 ? text.slice(Math.max(0, pos - 40), pos + 80) : "";
        out.push([score, item]);
      }
    }
    return out.sort((a, b) => b[0] - a[0]).slice(0, 30).map((x) => x[1]);
  }
  const dlg = document.getElementById("search-dlg");
  const sInput = document.getElementById("search-input");
  const sResults = document.getElementById("search-results");
  let sel = 0;
  function drawResults() {
    const r = search(sInput.value);
    sel = Math.min(sel, Math.max(0, r.length - 1));
    sResults.innerHTML = r.map((x, i) => `<li><a href="${x.href}" class="${i === sel ? "sel" : ""}" ${x.scroll ? `data-scroll="${x.scroll}"` : ""}><span class="k">${esc(x.kind)}</span><span>${esc(x.title)}</span>${x.snip ? `<span class="s">…${esc(x.snip)}…</span>` : ""}</a></li>`).join("") ||
      (sInput.value ? `<li class="muted small" style="padding:10px">No matches.</li>` : `<li class="muted small" style="padding:10px">Search day titles, explainers, resources, glossary terms and Q&amp;A.</li>`);
  }
  function openSearch() {
    if (typeof dlg.showModal === "function") dlg.showModal(); else dlg.setAttribute("open", "");
    sInput.value = ""; sel = 0; drawResults(); sInput.focus();
  }
  function closeSearch() { if (dlg.open) dlg.close ? dlg.close() : dlg.removeAttribute("open"); }

  /* ---------------- router ---------------- */
  let pendingScroll = null;
  function route() {
    if (!D.glossary) return; // data still loading: the loader calls route() for the current hash when it's done
    const r = (location.hash || "#overview").slice(1).toLowerCase() || "overview";
    document.querySelectorAll("#nav a").forEach((a) => {
      const target = a.getAttribute("href").slice(1);
      const active = target === r || (isDayRoute(r) && target === `track-${r[0]}`) || (r.startsWith("term-") && target === "glossary");
      a.toggleAttribute("aria-current", false);
      if (active) a.setAttribute("aria-current", "page");
    });
    if (r === "overview") renderOverview();
    else if (/^track-[abc]$/.test(r)) renderTrack(r.slice(-1).toUpperCase());
    else if (isDayRoute(r)) {
      const id = idFromRoute(r);
      ui.open.add(id);
      renderTrack(id[0], id);
      requestAnimationFrame(() => { const el = document.getElementById(`card-${r}`); if (el) el.scrollIntoView({ block: "start" }); });
    }
    else if (r === "glossary") renderGlossary();
    else if (r.startsWith("term-")) renderGlossary(r.slice(5));
    else if (r === "qa") renderQA();
    else if (r === "playbook") renderSections("Git & GitHub playbook", "How the team works", "The workflow every day card refers to: branches, commits, PRs, CI and weekly tags.", D.playbook.sections);
    else if (r === "datasets") renderDatasets();
    else if (r === "progress") renderProgress();
    else { app.innerHTML = `<div class="page-head"><h1>Page not found</h1><p class="lede">There's no page called “${esc(r)}”. Try the <a href="#overview">overview</a>.</p></div>`; }
    if (pendingScroll) {
      const id = pendingScroll; pendingScroll = null;
      requestAnimationFrame(() => { const el = document.getElementById(id); if (el) { el.scrollIntoView({ block: "start" }); if (el.focus && el.tagName === "INPUT") el.focus(); } });
    } else if (!isDayRoute(r) && !r.startsWith("term-")) window.scrollTo(0, 0);
  }
  const rerender = () => { const y = window.scrollY; route(); window.scrollTo(0, y); };

  /* ---------------- events ---------------- */
  document.addEventListener("click", (e) => {
    const t = e.target.closest("[data-toggle],[data-week],[data-today],[data-complete],[data-copy],[data-more-hint],[data-qa-track],[data-scroll],#search-open,#export-copy,#import-merge,#import-replace,#reset-1,#reset-2");
    if (!t) return;
    if (t.dataset.scroll && t.tagName === "A") {
      const href = t.getAttribute("href");
      if (href && href !== location.hash && !(href === "#overview" && !location.hash)) { pendingScroll = t.dataset.scroll; closeSearch(); return; }
      e.preventDefault(); closeSearch();
      const el = document.getElementById(t.dataset.scroll);
      if (el) el.scrollIntoView({ block: "start" });
      return;
    }
    if (t.dataset.toggle) {
      const id = t.dataset.toggle;
      ui.open.has(id) ? ui.open.delete(id) : ui.open.add(id);
      const card = t.closest(".day");
      card.outerHTML = renderDayCard(dayIndex.get(id));
      return;
    }
    if (t.dataset.week) {
      const track = location.hash.slice(1).toLowerCase().match(/^(?:track-)?([abc])/)[1].toUpperCase();
      ui.week[track] = Number(t.dataset.week);
      if (isDayRoute(location.hash.slice(1).toLowerCase())) location.hash = `track-${track.toLowerCase()}`;
      else renderTrack(track);
      return;
    }
    if (t.dataset.today) {
      const wd = todayWD();
      if (!wd) return;
      const day = D.tracks[t.dataset.today].days.find((d) => d.week === wd.week && d.day === (wd.sunday ? Math.min(wd.day + 1, 6) : wd.day));
      if (day) location.hash = slugId(day.id);
      return;
    }
    if (t.dataset.complete) {
      const id = t.dataset.complete;
      if (state.done[id]) delete state.done[id];
      else state.done[id] = new Date().toISOString().slice(0, 10);
      saveState(); rerender();
      toast(state.done[id] ? `${id} complete` : `${id} marked not complete`);
      return;
    }
    if (t.dataset.copy) { const pre = document.getElementById(t.dataset.copy); copyText(pre.innerText, t); return; }
    if (t.dataset.moreHint) {
      const hidden = [...document.querySelectorAll(`[data-hint="${t.dataset.moreHint}"][hidden]`)];
      if (hidden[0]) hidden[0].hidden = false;
      if (hidden.length <= 1) t.hidden = true;
      return;
    }
    if (t.dataset.qaTrack) { ui.qaTrack = t.dataset.qaTrack; renderQA(); return; }
    if (t.id === "search-open") { openSearch(); return; }
    if (t.id === "export-copy") { const box = document.getElementById("export-box"); box.select(); copyText(box.value, t); return; }
    if (t.id === "import-merge" || t.id === "import-replace") {
      const msg = document.getElementById("import-msg");
      try {
        const inc = JSON.parse(document.getElementById("import-box").value);
        if (!inc || typeof inc !== "object" || typeof inc.checks !== "object") throw new Error("missing checks");
        if (t.id === "import-replace") state = { v: 1, checks: {}, done: {}, start: "" };
        Object.assign(state.checks, inc.checks || {});
        Object.assign(state.done, inc.done || {});
        if (inc.start) state.start = inc.start;
        saveState(); renderProgress(); toast("Progress imported");
      } catch (err) {
        msg.textContent = "That isn't progress JSON from this site. Copy it again with “Copy progress” and paste the whole thing.";
      }
      return;
    }
    if (t.id === "reset-1") { document.getElementById("reset-2").hidden = false; t.hidden = true; return; }
    if (t.id === "reset-2") { state = { v: 1, checks: {}, done: {}, start: "" }; saveState(); renderProgress(); toast("Progress cleared"); return; }
  });

  document.addEventListener("change", (e) => {
    const t = e.target;
    if (t.dataset && t.dataset.check) {
      if (t.checked) state.checks[t.dataset.check] = 1; else delete state.checks[t.dataset.check];
      saveState();
      const day = dayIndex.get(t.dataset.day);
      const items = dayItems(day);
      const all = items.every((i) => state.checks[ck(day, i.key)]);
      const card = t.closest(".day");
      const p = dayProgress(day);
      const bar = card.querySelector(".day-right .bar i"), pct = card.querySelector(".day-right .pct");
      if (bar) bar.style.width = `${(p.pct * 100).toFixed(0)}%`;
      if (pct) pct.textContent = `${p.n}/${p.of}`;
      t.closest(".step")?.classList.toggle("is-done", t.checked);
      const btn = card.querySelector("[data-complete]");
      if (btn && !state.done[day._key || day.id]) { btn.disabled = !all; btn.nextElementSibling.textContent = all ? "Everything is ticked." : `Unlocks when all ${items.length} items are ticked.`; }
      return;
    }
    if (t.id === "start-date") { state.start = t.value; saveState(); rerender(); return; }
    if (t.id === "qa-topic") { ui.qaTopic = t.value; renderQA(); return; }
  });
  document.addEventListener("input", (e) => {
    if (e.target.id === "qa-text") {
      ui.qaText = e.target.value;
      const pos = e.target.selectionStart;
      renderQA();
      const box = document.getElementById("qa-text"); box.focus(); box.setSelectionRange(pos, pos);
    }
    if (e.target === sInput) { sel = 0; drawResults(); }
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !dlg.open && !/^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName)) { e.preventDefault(); openSearch(); }
    if (dlg.open) {
      const links = sResults.querySelectorAll("a");
      if (e.key === "ArrowDown") { e.preventDefault(); sel = Math.min(sel + 1, links.length - 1); drawResults(); }
      if (e.key === "ArrowUp") { e.preventDefault(); sel = Math.max(sel - 1, 0); drawResults(); }
      if (e.key === "Enter" && links[sel]) { e.preventDefault(); links[sel].click(); }
    }
  });
  sResults.addEventListener("click", (e) => { if (e.target.closest("a")) setTimeout(closeSearch, 0); });
  dlg.addEventListener("click", (e) => { if (e.target === dlg) closeSearch(); });
  window.addEventListener("hashchange", route);

  /* ---------------- boot ---------------- */
  async function boot() {
    loadState();
    const files = ["overview", "track-a", "track-b", "track-c", "glossary", "qa", "playbook", "datasets"];
    try {
      const docs = await Promise.all(files.map((f) => fetch(`data/${f}.json`).then((r) => { if (!r.ok) throw new Error(`${f}.json: HTTP ${r.status}`); return r.json(); })));
      [D.overview, D.tracks.A, D.tracks.B, D.tracks.C, D.glossary, D.qa, D.playbook, D.datasets] = docs;
    } catch (err) {
      app.innerHTML = `<div class="error-box"><h1 style="font-size:1.3rem">The roadmap data didn't load</h1><p>${esc(err.message)}</p><p class="small">Opening <code>index.html</code> straight from disk blocks <code>fetch()</code>. Serve the folder instead: <code>python3 -m http.server -d roadmap 8000</code>, then open <code>http://localhost:8000</code>.</p></div>`;
      return;
    }
    for (const t of TRACKS) for (const d of D.tracks[t].days) dayIndex.set(d.id, d);
    for (const g of D.glossary.terms) termIndex.set(g.slug, g);
    buildSearch();
    route();
  }
  boot();
})();
