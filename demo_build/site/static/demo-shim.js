/* Demo shim for the hosted build.

   The front end (static/app.js) is byte-identical to the repository version.
   Flask is not here, so this file stands in for the five endpoints app.js
   talks to, serving one real, pre-computed 1QM2 run from static JSON:

     GET  /api/jobs               -> the recorded run, as a reopenable job
     POST /api/run                -> accepts, then replays the recorded run
     GET  /api/stream/<id>        -> EventSource replay of the real progress
                                     events, with their real elapsed times
     GET  /api/results/<id>       -> demo/results.json
     GET  /api/heatmap/<id>       -> demo/heatmap.json
     GET  /api/structure/<id>     -> demo/1QM2-pdb.txt
     GET  /api/download/<id>/<f>  -> demo/files/<f> where bundled

   The structure is bundled as 1QM2-pdb.txt, not .pdb: the static host refuses
   to serve .pdb (HTTP 415). The bytes are the original file, and 3Dmol is
   handed the text with an explicit "pdb" format, so nothing else changes.

   It computes no science. Every number it serves was written by the pipeline
   on a real run; the only invention is the clock, which is compressed so a
   ten-minute scan replays in about forty seconds.
*/
(function () {
  "use strict";

  const JOB = "demo-1qm2";
  /* Replay speed. A query string cannot be relied on here: when the page is
     embedded in a viewer the shim sees the frame's URL, not the address bar.
     So the banner carries the control, and this is just the starting value. */
  let SPEED = 15;
  const base = p => new URL(p, document.baseURI).toString();
  /* the static host answers 415 for some extensions, so those are bundled with
     ".txt" appended; the saved file still carries its real name */
  const REFUSED = [".pml"];
  const served = n => REFUSED.some(e => n.endsWith(e)) ? n + ".txt" : n;

  let cache = {};
  const load = async name => {
    if (!cache[name]) cache[name] = fetch(base("demo/" + name)).then(r => r.json());
    return cache[name];
  };

  const json = obj => new Response(JSON.stringify(obj),
    { status: 200, headers: { "Content-Type": "application/json" } });

  const realFetch = window.fetch.bind(window);

  window.fetch = async function (input, init) {
    const url = typeof input === "string" ? input : (input && input.url) || "";
    const path = url.replace(/^https?:\/\/[^/]+/, "");

    if (url.indexOf("files.rcsb.org") !== -1) {
      const txt = await (await realFetch(base("demo/1QM2-pdb.txt"))).text();
      return new Response(txt, { status: 200 });
    }
    if (path === "/api/jobs") {
      return json(await load("jobs.json"));
    }
    if (path === "/api/run") {
      return json({ job_id: JOB, params: (await load("jobs.json"))[0].params || {}, chain: "A" });
    }
    if (path.indexOf("/api/results/") === 0) {
      return json(await load("results.json"));
    }
    if (path.indexOf("/api/heatmap/") === 0) {
      return json(await load("heatmap.json"));
    }
    if (path.indexOf("/api/structure/") === 0) {
      const txt = await (await realFetch(base("demo/1QM2-pdb.txt"))).text();
      return new Response(txt, { status: 200 });
    }
    if (path.indexOf("/api/download/") === 0) {
      return realFetch(base("demo/files/" + served(decodeURIComponent(path.split("/").pop()))));
    }
    return realFetch(input, init);
  };

  /* ---- EventSource replay ---------------------------------------------- */
  const RealES = window.EventSource;

  function ReplayES(url) {
    if (String(url).indexOf("/api/stream/") === -1) return new RealES(url);

    const self = this;
    this.onmessage = null;
    this.onerror = null;
    this.readyState = 0;
    this._timers = [];
    this.close = function () {
      self.readyState = 2;
      self._timers.forEach(clearTimeout);
      self._timers = [];
    };

    load("events.json").then(function (all) {
      if (self.readyState === 2) return;
      self.readyState = 1;

      /* The ddG and pair stages tick once per mutation and once per pair, which
         is thousands of events. Keep every stage's first and last tick and thin
         the middle, so the log still scrolls but the browser is not holding
         thousands of timers. Nothing but the tick rate is changed. */
      const MAX = 600;
      let events = all;
      if (all.length > MAX) {
        const byStage = {};
        all.forEach(function (e, i) {
          const k = e.type === "progress" ? e.stage : e.type;
          (byStage[k] = byStage[k] || []).push(i);
        });
        const keep = new Set();
        Object.keys(byStage).forEach(function (k) {
          const idx = byStage[k];
          const budget = Math.max(2, Math.round(MAX * idx.length / all.length));
          const step = Math.max(1, Math.floor(idx.length / budget));
          for (let j = 0; j < idx.length; j += step) keep.add(idx[j]);
          keep.add(idx[0]);
          keep.add(idx[idx.length - 1]);
        });
        all.forEach(function (e, i) { if (e.type !== "progress" || e.extra) keep.add(i); });
        events = all.filter(function (_, i) { return keep.has(i); });
      }

      /* Real elapsed seconds, compressed by SPEED. Events sharing a second are
         spread evenly inside that compressed second rather than stacked. */
      const perSec = 1000 / SPEED;
      const groups = {};
      events.forEach(function (e) { groups[e.t || 0] = (groups[e.t || 0] || 0) + 1; });
      const seen = {};
      events.forEach(function (ev, i) {
        const t = ev.t || 0;
        const k = (seen[t] = (seen[t] || 0));
        seen[t] = k + 1;
        const at = t * perSec + (groups[t] > 1 ? (k / groups[t]) * perSec : 0);
        self._timers.push(setTimeout(function () {
          if (self.readyState === 2 || !self.onmessage) return;
          self.onmessage({ data: JSON.stringify(ev) });
          if (ev.type === "done" || ev.type === "error") {
            self._timers.push(setTimeout(function () {
              if (self.onmessage) self.onmessage({ data: '{"type":"close"}' });
            }, 60));
          }
        }, at));
      });
    });
  }
  ReplayES.prototype.addEventListener = function () {};
  window.EventSource = ReplayES;

  /* ---- downloads ------------------------------------------------------- */
  document.addEventListener("click", function (e) {
    const a = e.target.closest && e.target.closest('a[href*="/api/download/"]');
    if (!a) return;
    e.preventDefault();
    const name = decodeURIComponent(a.getAttribute("href").split("/").pop());
    const link = document.createElement("a");
    link.href = base("demo/files/" + served(name));
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }, true);

  /* ---- banner ---------------------------------------------------------- */
  window.addEventListener("DOMContentLoaded", function () {
    const b = document.createElement("div");
    b.id = "demo-banner";
    b.innerHTML =
      "<b>Hosted demo.</b> Same front end as the local app, serving one " +
      "pre-computed 1QM2 run. <b>Run the scan</b> replays the real progress " +
      "events; everything in the tabs below is the pipeline's own output. " +
      "Uploading another structure needs the local app.";

    const ctl = document.createElement("span");
    ctl.id = "demo-speed";
    ctl.innerHTML = " &nbsp;Replay speed: ";
    [["15\u00d7 (~40 s)", 15], ["40\u00d7 (~15 s)", 40], ["real time (9.5 min)", 1]]
      .forEach(function (opt) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = opt[0];
        btn.className = opt[1] === SPEED ? "on" : "";
        btn.onclick = function () {
          SPEED = opt[1];
          [...ctl.querySelectorAll("button")].forEach(function (o) {
            o.className = o === btn ? "on" : "";
          });
        };
        ctl.appendChild(btn);
      });
    b.appendChild(ctl);
    document.body.insertBefore(b, document.body.firstChild);
  });
})();
