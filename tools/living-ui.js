/* living-ui.js — the "live system" layer: makes app-like pages and HTML reports feel alive.
 * Dependency-free, data-attribute driven, companion to motion-kit.js. Respects prefers-reduced-motion and
 * ?motion=static (one still frame, no loops). Pauses canvases off screen and on hidden tabs.
 *
 *   <svg data-sigil="gimbal"></svg>            line-drawn icon with moving parts; wakes when its link/card is hovered
 *        data-sigil-live                       …always moving (logos, empty states)
 *        kinds: gimbal orbit bindu constellation yantra wheel crescent comet
 *   <canvas data-universe="hero">               parallax stars, nebulae, shooting stars; with data-ring="A,B,C,…" a
 *        data-ring="…" data-riders="5"         ring of labelled nodes (a plexus the cursor pushes, springing back) and
 *        data-front="#canvasId"                riders that light the node they pass; data-front draws the near half of
 *                                              the ring on a canvas stacked above the content (planetary-ring depth)
 *   <canvas data-universe="ambient">           a faint fixed sky behind every page
 *   <div data-stagger>                          children enter one after another when the block scrolls into view
 *   <path data-flow> / data-flow-dot            dashes flow along the path; a dot travels it
 *   <rect data-grow="y"> / <i data-grow="x">     bars grow from their base when revealed
 *   <circle data-halo>                          a soft expanding halo
 */
(function () {
  "use strict";
  const params = new URLSearchParams(location.search);
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches || params.get("motion") === "static";
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };

  /* ── sigils: 48×48 line icons with parts that move ─────────────────────────────────────────────────────────── */
  const SIGILS = {
    gimbal(g) {
      const p = el("g", { class: "lu-precess" }, g);
      [[21, "lu-r1", [45, 24, 2.4]], [15.5, "lu-r2", [24, 8.5, 2]], [10, "lu-r3", [34, 24, 1.6]]].forEach(([r, cls, [x, y, rr]]) => {
        const ring = el("g", { class: "lu-ring " + cls }, p); el("circle", { cx: 24, cy: 24, r, class: "lu-line" }, ring); el("circle", { cx: x, cy: y, r: rr, class: "lu-dot" }, ring);
      });
      el("circle", { cx: 24, cy: 24, r: 3.6, class: "lu-core" }, g);
    },
    orbit(g) {
      const a = el("g", { class: "lu-spin" }, g); el("ellipse", { cx: 24, cy: 24, rx: 20, ry: 7.5, transform: "rotate(-28 24 24)", class: "lu-line" }, a); el("circle", { cx: 41.6, cy: 14.6, r: 2.4, class: "lu-core" }, a);
      const b = el("g", { class: "lu-spin-rev" }, g); el("ellipse", { cx: 24, cy: 24, rx: 20, ry: 7.5, transform: "rotate(32 24 24)", class: "lu-line lu-soft" }, b);
      el("circle", { cx: 24, cy: 24, r: 3.4, class: "lu-core" }, g);
    },
    bindu(g) { [8, 14, 20].forEach((r, i) => el("circle", { cx: 24, cy: 24, r, class: "lu-line lu-ripple", style: `--k:${i}` }, g)); el("circle", { cx: 24, cy: 24, r: 3.4, class: "lu-core" }, g); },
    constellation(g) {
      const pts = [[9, 33], [16, 21], [25, 25], [33, 13], [40, 21]];
      el("polyline", { points: pts.map(p => p.join(",")).join(" "), class: "lu-line lu-draw" }, g);
      pts.forEach(([x, y], i) => el("path", { d: `M${x} ${y - 3.4}L${x + 1} ${y - 1}L${x + 3.4} ${y}L${x + 1} ${y + 1}L${x} ${y + 3.4}L${x - 1} ${y + 1}L${x - 3.4} ${y}L${x - 1} ${y - 1}Z`, class: "lu-star", style: `--k:${i}` }, g));
    },
    yantra(g) {
      el("circle", { cx: 24, cy: 24, r: 20.5, class: "lu-line" }, g);
      el("path", { d: "M24 7L39 33H9Z", class: "lu-line lu-fill" }, el("g", { class: "lu-spin" }, g));
      el("path", { d: "M24 41L9 15H39Z", class: "lu-line lu-fill lu-soft" }, el("g", { class: "lu-spin-rev" }, g));
      el("circle", { cx: 24, cy: 24, r: 2.6, class: "lu-core" }, g);
    },
    wheel(g) {
      el("circle", { cx: 24, cy: 24, r: 20, class: "lu-line" }, g);
      const s = el("g", { class: "lu-spin" }, g);
      for (let i = 0; i < 12; i++) { const a = i * Math.PI / 6; el("line", { x1: 24 + Math.cos(a) * 7, y1: 24 + Math.sin(a) * 7, x2: 24 + Math.cos(a) * 17, y2: 24 + Math.sin(a) * 17, class: "lu-line" + (i % 3 ? "" : " lu-key") }, s); }
      el("circle", { cx: 24, cy: 24, r: 2.6, class: "lu-core" }, g);
    },
    crescent(g) {
      const id = "lu-m" + Math.random().toString(36).slice(2, 8);
      const cp = el("clipPath", { id }, el("defs", {}, g)); el("circle", { cx: 24, cy: 24, r: 15 }, cp);
      el("circle", { cx: 24, cy: 24, r: 15, class: "lu-moon" }, g); el("circle", { cx: 31, cy: 20, r: 14, class: "lu-shadow", "clip-path": `url(#${id})` }, g);
      el("circle", { cx: 24, cy: 24, r: 21, class: "lu-line lu-dash" }, g);
    },
    comet(g) { el("path", { d: "M10 38C18 32 24 26 31 17", class: "lu-line lu-tail" }, g); el("path", { d: "M6 31C14 27 20 23 29 15", class: "lu-line lu-tail lu-soft" }, g); el("circle", { cx: 33, cy: 15, r: 4.4, class: "lu-core lu-head" }, g); },
  };
  function sigils(root) {
    root.querySelectorAll("svg[data-sigil]:not([data-lu])").forEach(svg => {
      const kind = svg.dataset.sigil, make = SIGILS[kind]; if (!make) return;
      svg.dataset.lu = "1"; svg.setAttribute("viewBox", "0 0 48 48"); svg.setAttribute("aria-hidden", "true"); svg.classList.add("lu-sigil", "lu-" + kind);
      if (svg.hasAttribute("data-sigil-live")) svg.classList.add("lu-live");
      make(el("g", {}, svg));
    });
  }

  /* ── stagger, grow and flow: entrances when an element scrolls into view ────────────────────────────────────── */
  function entrances(root) {
    const io = reduced ? null : new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("lu-in"); io.unobserve(e.target); } }), { threshold: .12 });
    root.querySelectorAll("[data-stagger]:not([data-lu])").forEach(b => { b.dataset.lu = "1"; [...b.children].forEach((c, i) => c.style.setProperty("--lu-i", Math.min(i, 24))); io ? io.observe(b) : b.classList.add("lu-in"); });
    root.querySelectorAll("[data-grow]:not([data-lu])").forEach(b => { b.dataset.lu = "1"; io ? io.observe(b) : b.classList.add("lu-in"); });
    root.querySelectorAll("path[data-flow-dot]:not([data-lu])").forEach(p => {
      p.dataset.lu = "1"; if (reduced) return;
      const svg = p.ownerSVGElement, dot = el("circle", { r: p.dataset.flowDot || 5, class: "lu-flowdot", fill: p.getAttribute("stroke") || "currentColor" }, svg);
      el("animateMotion", { dur: (p.dataset.flowDur || 1.4) + "s", repeatCount: "indefinite", path: p.getAttribute("d") }, dot);
    });
  }

  /* ── universe: stars, nebulae, an optional labelled ring with riders, shooting stars ───────────────────────── */
  function universe(canvas) {
    if (canvas.dataset.lu) return; canvas.dataset.lu = "1";
    const mode = canvas.dataset.universe === "ambient" ? "ambient" : "hero", ctx = canvas.getContext("2d"); if (!ctx) return;
    const front = canvas.dataset.front ? document.querySelector(canvas.dataset.front) : null, fctx = (front && front.getContext("2d")) || ctx;
    const labels = (canvas.dataset.ring || "").split(",").map(s => s.trim()).filter(Boolean), nRiders = +(canvas.dataset.riders || (labels.length ? 5 : 0));
    const dpr = Math.min(window.devicePixelRatio || 1, 2), mouse = { x: -1e4, y: -1e4, in: false };
    let w = 0, h = 0, stars = [], nodes = [], visible = true, last = 0;
    const riders = Array.from({ length: nRiders }, (_, i) => ({ a: i * 1.7, speed: [1, 13, .5, 1.4, .08, 1.2, .03][i % 7], hue: ["245,170,60", "225,230,255", "232,92,80", "108,207,140", "245,196,81", "255,182,222", "143,123,255"][i % 7] }));
    const geo = () => { const wide = w > 900 * dpr, rx = wide ? w * .33 : w * .56; return { cx: wide ? w * .72 : w * .5, cy: wide ? h * .5 : h * .7, rx, ry: rx * .3, tilt: -.3 }; };
    const on = a => { const e = geo(), x = Math.cos(a) * e.rx, y = Math.sin(a) * e.ry; return [e.cx + x * Math.cos(e.tilt) - y * Math.sin(e.tilt), e.cy + x * Math.sin(e.tilt) + y * Math.cos(e.tilt), Math.sin(a)]; };
    const layer = d => d > 0 ? fctx : ctx;
    function seed() {
      const r = canvas.getBoundingClientRect(); w = canvas.width = Math.max(1, r.width * dpr | 0); h = canvas.height = Math.max(1, r.height * dpr | 0);
      if (front) { front.width = w; front.height = h; }
      const n = Math.min(520, r.width * r.height / (mode === "hero" ? 5200 : 9000) | 0);
      stars = Array.from({ length: n }, () => { const z = Math.random(); return { x: Math.random() * w, y: Math.random() * h, z, r: (.35 + z * 1.25) * dpr, tw: .6 + Math.random() * 2.2, ph: Math.random() * 6.28 }; });
      nodes = labels.map((name, i) => { const a = i / labels.length * 6.2832, [x, y] = on(a); return { a, name, x, y, hx: x, hy: y, vx: 0, vy: 0, lit: 0 }; });
    }
    const meteors = [];
    function frame(t) {
      const dt = last ? Math.min(3, (t - last) / 16.67) : 1; last = t;
      ctx.clearRect(0, 0, w, h); if (fctx !== ctx) fctx.clearRect(0, 0, w, h);
      for (const [x, y, r, c, a] of [[.18, .85, .55, "143,123,255", mode === "hero" ? .22 : .07], [.92, .08, .42, "43,179,192", mode === "hero" ? .16 : .05]]) {
        const g = ctx.createRadialGradient(x * w, y * h, 0, x * w, y * h, r * Math.max(w, h)); g.addColorStop(0, `rgba(${c},${a})`); g.addColorStop(1, `rgba(${c},0)`); ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
      }
      const ox = mouse.in ? mouse.x / w - .5 : 0, oy = mouse.in ? mouse.y / h - .5 : 0;
      for (const s of stars) { const par = s.z * s.z * 18 * dpr, x = ((s.x - ox * par + t * .004 * s.z * dpr) % w + w) % w, y = s.y - oy * par, a = .35 + .65 * (.5 + .5 * Math.sin(t * .001 * s.tw + s.ph)) * (.4 + s.z * .6);
        ctx.fillStyle = `rgba(226,222,255,${a})`; ctx.beginPath(); ctx.arc(x, y, s.r, 0, 6.2832); ctx.fill(); }
      if (nodes.length) {
        const e = geo();
        for (const [c, f, to] of [[ctx, Math.PI, 2 * Math.PI], [fctx, 0, Math.PI]]) { c.save(); c.translate(e.cx, e.cy); c.rotate(e.tilt); c.strokeStyle = "rgba(143,123,255,.16)"; c.lineWidth = 14 * dpr; c.beginPath(); c.ellipse(0, 0, e.rx, e.ry, 0, f, to); c.stroke(); c.restore(); }
        for (const n of nodes) {
          const dx = n.x - mouse.x, dy = n.y - mouse.y, d = Math.hypot(dx, dy), R = 120 * dpr;
          if (d < R && d > .1) { const f = (1 - d / R) * .9 * dpr; n.vx += dx / d * f; n.vy += dy / d * f; }
          n.a += reduced ? 0 : .000012 * dt * 16; const [hx, hy] = on(n.a); n.hx = hx; n.hy = hy;
          n.vx = (n.vx + (n.hx - n.x) * .02) * .9; n.vy = (n.vy + (n.hy - n.y) * .02) * .9; n.x += n.vx * dt; n.y += n.vy * dt; n.lit = Math.max(0, n.lit - .012 * dt);
        }
        nodes.forEach((a, i) => { const b = nodes[(i + 1) % nodes.length], c = layer(Math.sin(a.a) + Math.sin(b.a)); c.strokeStyle = `rgba(183,169,255,${.22 + Math.max(a.lit, b.lit) * .4})`; c.lineWidth = dpr; c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke(); });
        let hover = null, best = 26 * dpr;
        for (const n of nodes) { const c = layer(Math.sin(n.a)), r = (1.8 + n.lit * 2.4) * dpr, g = c.createRadialGradient(n.x, n.y, 0, n.x, n.y, r * 4);
          g.addColorStop(0, `rgba(255,240,200,${.8 + n.lit * .2})`); g.addColorStop(1, "rgba(255,240,200,0)"); c.fillStyle = g; c.beginPath(); c.arc(n.x, n.y, r * 4, 0, 6.2832); c.fill();
          const dd = Math.hypot(n.x - mouse.x, n.y - mouse.y); if (dd < best) { best = dd; hover = n; } }
        for (const rd of riders) { rd.a += rd.speed * .00006 * dt * 16; const [x, y, dep] = on(rd.a), c = layer(dep), r = 3.2 * dpr, g = c.createRadialGradient(x, y, 0, x, y, r * 4);
          g.addColorStop(0, `rgba(${rd.hue},.9)`); g.addColorStop(1, `rgba(${rd.hue},0)`); c.fillStyle = g; c.beginPath(); c.arc(x, y, r * 4, 0, 6.2832); c.fill();
          const k = ((Math.floor((((rd.a % 6.2832) + 6.2832) % 6.2832) / (6.2832 / nodes.length))) % nodes.length); nodes[k].lit = Math.min(1, nodes[k].lit + .05 * dt); }
        if (hover) { fctx.font = `${12 * dpr}px Inter, system-ui, sans-serif`; fctx.fillStyle = "rgba(255,236,190,.95)"; fctx.fillText(hover.name, hover.x + 10 * dpr, hover.y - 10 * dpr); }
      }
      if (!reduced && Math.random() < (mode === "hero" ? .006 : .0015) * dt) meteors.push({ x: Math.random() * w, y: -10, vx: (Math.random() < .5 ? 1 : -1) * 6 * dpr, vy: 4 * dpr, life: 1 });
      for (let i = meteors.length - 1; i >= 0; i--) { const m = meteors[i]; m.x += m.vx * dt; m.y += m.vy * dt; m.life -= .012 * dt; if (m.life <= 0) { meteors.splice(i, 1); continue; }
        const g = ctx.createLinearGradient(m.x, m.y, m.x - m.vx * 14, m.y - m.vy * 14); g.addColorStop(0, `rgba(255,240,210,${m.life})`); g.addColorStop(1, "rgba(255,240,210,0)");
        ctx.strokeStyle = g; ctx.lineWidth = 1.4 * dpr; ctx.beginPath(); ctx.moveTo(m.x, m.y); ctx.lineTo(m.x - m.vx * 14, m.y - m.vy * 14); ctx.stroke(); }
    }
    seed(); addEventListener("resize", () => { seed(); if (reduced) frame(1); });
    const track = mode === "hero" ? canvas.parentElement || canvas : window;
    track.addEventListener("pointermove", ev => { const r = canvas.getBoundingClientRect(); mouse.x = (ev.clientX - r.left) * dpr; mouse.y = (ev.clientY - r.top) * dpr; mouse.in = true; });
    track.addEventListener("pointerleave", () => { mouse.in = false; mouse.x = mouse.y = -1e4; });
    if (reduced) { frame(1); canvas.dataset.universe += " still"; return; }
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);
    const tick = t => { if (visible && !document.hidden) frame(t); else last = 0; requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }

  function init(root = document) { sigils(root); entrances(root); root.querySelectorAll("canvas[data-universe]").forEach(universe); }
  window.LivingUI = { init, sigils, universe, reduced };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => init()); else init();
  // pages that render views later (hash routers, SPAs) call LivingUI.init(viewElement) after drawing
})();
