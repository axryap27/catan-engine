// The page of tools/web.py. The server owns the game: this file draws the last state it sent and
// sends back moves taken from its list of legal ones.
"use strict";

const $ = id => document.getElementById(id);
const RES = ["brick", "lumber", "wool", "grain", "ore"];
const DEV = ["Knight", "Victory point", "Road building", "Year of plenty", "Monopoly"];
const DEV_TEXT = [
  "Move the robber, then take a card from a player beside it. Three knights played first earn the largest army, 2 points.",
  "Worth 1 point. It counts by itself and is never played.",
  "Build two roads for free.",
  "Take any two resources from the bank.",
  "Name a resource and take every card of it that your opponent holds."];
const A = {ROLL: 0, ROAD: 1, SETTLE: 2, CITY: 3, BUY: 4, DEV: 5, TRADE: 6, ROBBER: 7, STEAL: 8, DISCARD: 9, END: 10};
const P = {SETUP: 0, ROLL: 1, DISCARD: 2, ROBBER: 3, STEAL: 4, MAIN: 5, ROADS: 6, YOP: 7, MONO: 8, RECV: 9, OVER: 10};
const E = {SETTLE: 0, CITY: 1, ROAD: 2, GAIN: 3, SPEND: 4, DISCARD: 5, DICE: 6, ROBBER: 7, STEAL: 8, BUY: 9, DEV: 10,
  MONO: 11, LONGEST: 12, ARMY: 13, END: 14, OVER: 15};
const COST = {1: [0, 1], 2: [0, 1, 2, 3], 3: [3, 3, 4, 4, 4], 4: [2, 3, 4]};
const TOKEN = document.querySelector("meta[name=token]").content;
const S = 100;                                    // board units a hex side

let meta, live = null, log = [];                  // the server's game
let replay = null;                                // {data, i, playing}
let tool = null, give = null, get = null, card = null, picks = [0, 0, 0, 0, 0], sending = false;
let drawnBoard = null, before = null, poll = null, offline = false;
const keep = {
  get: (k, d) => { try { return localStorage.getItem("fifteen-" + k) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem("fifteen-" + k, v); } catch { /* private window */ } },
};
const on = {insight: keep.get("insight", "0") === "1", count: keep.get("count", "0") === "1"};

// ---- small helpers

function el(tag, attrs = {}, ...kids) {
  const svg = el.svg.has(tag);
  const n = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k.startsWith("aria-") && v != null) n.setAttribute(k, v);
    else if (v === true) n.setAttribute(k, "");
    else if (v !== false && v != null) n.setAttribute(k, v);
  }
  n.append(...kids.filter(k => k != null && k !== false));
  return n;
}
el.svg = new Set(["svg", "g", "path", "circle", "line", "polyline", "polygon", "text"]);
const count = (n, one, many = one + "s") => `${n} ${n === 1 ? one : many}`;
const cap = s => s[0].toUpperCase() + s.slice(1);
const pct = x => x > .995 && x < 1 ? "> 99%" : x < .005 && x > 0 ? "< 1%" : `${Math.round(100 * x)}%`;

async function call(path, body, signal) {
  const opt = {headers: {"X-Token": TOKEN}, signal};
  if (body) {
    opt.method = "POST";
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  const r = await fetch("/api/" + path, opt);
  const value = await r.json();
  if (!r.ok) throw Object.assign(new Error(value.error), {status: r.status});
  return value;
}

function banner(text) {
  $("banner").hidden = !text;
  $("banner").textContent = text || "";
}

// ---- drawings: 24 x 24 icons for cards, and map symbols for the land

const ICON = {
  brick: [["path", "M3 7h11v5H3zM10 13h11v5H10z", "var(--brick)"]],
  lumber: [["path", "M12 2l6 9h-3l4 7H5l4-7H6zM11 18h2v4h-2z", "var(--lumber)"]],
  wool: [["path", "M7 17a4 4 0 0 1-2-7 5 5 0 0 1 8-3 4 4 0 0 1 6 4 3.500 3.500 0 0 1-1 6zM9 17v4M16 17v4", "var(--wool)"]],
  grain: [["path", "M12 22V9M12 9c-3-2-2-5 0-7 2 2 3 5 0 7zM12 14c-4 0-5-2-5-4 3 0 5 1 5 4zM12 14c4 0 5-2 5-4-3 0-5 1-5 4zM12 19c-4 0-5-2-5-4 3 0 5 1 5 4zM12 19c4 0 5-2 5-4-3 0-5 1-5 4z", "var(--grain)"]],
  ore: [["path", "M3 19L8 8l4 4 4-8 5 15zM8 8l1 11M16 4l-1 15", "var(--ore)"]],
  dev: [["path", "M5 3h14v18H5zM8 12l4-5 4 5-4 5z", "var(--paper2)"]],
};
function icon(name) {
  return el("svg", {viewBox: "0 0 24 24", "aria-hidden": "true"}, ...ICON[name].map(([t, d, fill]) =>
    el(t, {d, fill, stroke: "var(--ink)", "stroke-width": 1.4, "stroke-linejoin": "round", "stroke-linecap": "round"})));
}
const pay = type => el("span", {class: "pay", "aria-hidden": "true"}, ...COST[type].map(r => icon(RES[r])));

const GLYPH = [
  "M-15 8q7-14 15-14t15 14M-8 3l-3 8M0-1v11M8 3l3 8",                       // hills
  "M0-16l9 14h-18zM0-6l11 15h-22zM0 9v7",                                   // forest
  "M-10 7q2-9-3-14M-6 7V-9M-2 7q-2-9 4-14",                                 // pasture
  "M-12 9v-14M-4 9V-9M4 9V-9M12 9v-14M-15-5h6M-7-9h6M1-9h6M9-5h6",          // grain
  "M-20 12L-5-14 10 12M2-2L10-12 24 12M-5-14l3 13-5 12M10-12l1 10",         // mountains
  "M-10 0h.1M0-6h.1M9 1h.1M-3 7h.1M5 9h.1",                                 // desert
];
const PLACES = [[-46, -28], [46, -28], [-50, 24], [50, 24], [0, -62], [0, 64], [-24, 49], [25, 49]];
const HOUSE = "M-15 13V-4L0-18 15-4V13z";
const TOWN = "M-24 15V-7L-11-20 2-7V-3H24V15z";
const PAWN = "M0-27a10 10 0 0 1 6 18c6 6 9 15 10 26h-32c1-11 4-20 10-26A10 10 0 0 1 0-27z";

const at = i => meta.geometry.vertices[i].map(c => c * S);
const hexAt = i => meta.geometry.hexes[i].map(c => c * S);
const edgeAt = i => meta.geometry.edges[i].map(at);
const mid = i => { const [[a, b], [c, d]] = edgeAt(i); return [(a + c) / 2, (b + d) / 2]; };
const hexPath = i => meta.geometry.hex_vertices[i].map((v, k) => (k ? "L" : "M") + at(v).join(" ")).join("") + "z";

/** What a corner touches, in words: "8 ore, 5 wool, 3:1 port". */
function corner(v) {
  const b = view.board;
  const land = meta.geometry.vertex_hexes[v].filter(h => b.token[h]).map(h => `${b.token[h]} ${RES[b.hex[h]]}`);
  const port = b.vertex_port[v];
  return [...land, ...(port == null ? [] : [port === 5 ? "3:1 port" : `2:1 ${RES[port]} port`])].join(", ");
}
const hexName = h => view.board.hex[h] === 5 ? "the desert" : `${view.board.token[h]} ${RES[view.board.hex[h]]}`;

function drawLand(b) {
  const all = b.hex.map((_, i) => hexPath(i)).join("");
  const land = [1, 2, 3].map(k => el("path", {class: "deep d" + k, d: all}));
  b.hex.forEach((t, i) => {
    const [x, y] = hexAt(i);
    land.push(el("path", {class: `hex t${t}`, d: hexPath(i)}));
    const g = el("g", {class: "glyph", transform: `translate(${x} ${y})`});
    PLACES.forEach(([dx, dy]) => g.append(el("path", {d: GLYPH[t], transform: `translate(${dx} ${dy}) scale(.8)`})));
    if (t !== 5) g.lastChild.remove(), g.lastChild.remove();
    land.push(g);
  });
  for (const [kind, v0, v1, h] of b.ports) {
    const [cx, cy] = hexAt(h), [a, c] = [at(v0), at(v1)];
    const m = [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2], k = .62;
    const x = m[0] + (m[0] - cx) * k, y = m[1] + (m[1] - cy) * k;
    for (const q of [a, c]) land.push(el("line", {class: "pier", x1: x, y1: y, x2: q[0], y2: q[1]}));
    const g = el("g", {class: "port", transform: `translate(${x} ${y})`}, el("circle", {r: 29}));
    g.append(el("text", {y: kind === 5 ? 7 : -5}, kind === 5 ? "3:1" : "2:1"));
    if (kind !== 5) {
      const i = icon(RES[kind]);
      for (const [k2, v] of Object.entries({x: -11, y: -2, width: 22, height: 22})) i.setAttribute(k2, v);
      g.append(i);
    }
    land.push(g);
  }
  return el("g", {}, ...land);
}

function drawTokens(b, rolled) {
  return el("g", {}, ...b.token.flatMap((n, i) => {
    if (!n) return [];
    const [x, y] = hexAt(i), pips = 6 - Math.abs(7 - n);
    const g = el("g", {class: `token${pips === 5 ? " hot" : ""}${n === rolled ? " rolled" : ""}`, transform: `translate(${x} ${y})`},
      el("circle", {class: "disc", r: 29}), el("text", {y: 8}, String(n)));
    for (let k = 0; k < pips; k++) g.append(el("circle", {class: "pip", r: 2.4, cx: (k - (pips - 1) / 2) * 7, cy: 17}));
    return [g];
  }));
}

const roadLine = (e, attrs) => {
  const [[a, b], [c, d]] = edgeAt(e), k = .17;
  return el("line", {x1: a + (c - a) * k, y1: b + (d - b) * k, x2: c - (c - a) * k, y2: d - (d - b) * k, ...attrs});
};

function drawPieces(p, old) {
  const g = el("g");
  p.roads.forEach((edges, o) => edges.forEach(e => {
    const fresh = old && !old.roads[o].includes(e) ? " fresh" : "";
    g.append(roadLine(e, {class: "road-case"}), roadLine(e, {class: `road o${o}${fresh}`}));
  }));
  for (const [v, o, city] of p.pieces) {
    const [x, y] = at(v);
    const same = old && old.pieces.some(q => q[0] === v && q[2] === city);
    g.append(el("g", {transform: `translate(${x} ${y})`},
      el("path", {class: `piece f${o}${old && !same ? " fresh" : ""}`, d: city ? TOWN : HOUSE})));
  }
  const [x, y] = hexAt(p.robber);
  g.append(el("g", {transform: `translate(${x - 47} ${y + 4})`},
    el("path", {class: "robber" + (old && old.robber !== p.robber ? " fresh" : ""), d: PAWN})));
  return g;
}

/** The legal places of one action type, as buttons on the board. */
function drawSpots(type, args) {
  return el("g", {}, ...args.map(arg => {
    const go = () => send([[type, arg]]);
    const g = el("g", {class: "spot", role: "button", tabindex: 0, "data-move": `${type}-${arg}`, onclick: go,
      onkeydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }});
    if (type === A.ROAD) {
      const [x, y] = mid(arg);
      g.append(roadLine(arg, {class: "way"}), el("circle", {class: "hit", cx: x, cy: y, r: 32}));
      const ends = meta.geometry.edges[arg].map(corner);
      g.setAttribute("aria-label", `Road between ${ends[0] || "the coast"} and ${ends[1] || "the coast"}`);
    } else if (type === A.ROBBER) {
      const [x, y] = hexAt(arg);
      g.append(el("circle", {class: "hit", cx: x, cy: y, r: 72}), el("circle", {class: "area", cx: x, cy: y, r: 42}));
      g.setAttribute("aria-label", `Robber to ${hexName(arg)}`);
    } else {
      const [x, y] = at(arg);
      g.append(el("circle", {class: "hit", cx: x, cy: y, r: 32}), el("circle", {class: "dot", cx: x, cy: y, r: 12}));
      g.setAttribute("aria-label", `${type === A.CITY ? "City" : "Settlement"} at ${corner(arg) || "the coast"}`);
    }
    return g;
  }));
}

/** Letters on the board for the places named in a list of moves. */
function drawFlags(thought) {
  const g = el("g");
  thought.top.forEach(([type, arg], i) => {
    const place = type === A.ROAD ? mid(arg) : type === A.SETTLE || type === A.CITY ? at(arg) : type === A.ROBBER ? hexAt(arg) : null;
    if (!place) return;
    g.append(el("g", {class: "flag", "data-flag": i, transform: `translate(${place[0]} ${place[1] - (type === A.ROBBER ? 50 : 0)})`},
      el("circle", {r: 16}), el("text", {y: 8}, "ABCDE"[i])));
  });
  return g;
}

// ---- words

function name(seat, start) {
  const v = view;
  if (v.me != null) return seat === v.me ? (start ? "You" : "you") : (start ? "The bot" : "the bot");
  return title(seat);
}
function title(seat) {
  const v = view, kind = v.players[seat];
  if (v.me != null) return seat === v.me ? "You" : `Bot (${v.players[seat]})`;
  if (kind === "greedy") return "Greedy bot";
  return v.players[0] === v.players[1] ? (seat === 0 ? "Bot, first" : "Bot, second") : `Bot (${kind})`;
}
const verb = (seat, base) => view.me === seat ? base : base + (/(ch|s)$/.test(base) ? "es" : "s");
const pile = h => h.map((n, r) => n ? `${n} ${RES[r]}` : null).filter(Boolean).join(", ");

function moveName(phase, type, arg) {
  if (phase === P.YOP) return `Take ${RES[arg]}`;
  if (phase === P.MONO) return `Name ${RES[arg]}`;
  switch (type) {
    case A.ROLL: return "Roll the dice";
    case A.ROAD: return "Road";
    case A.SETTLE: return `Settlement: ${corner(arg)}`;
    case A.CITY: return `City: ${corner(arg)}`;
    case A.BUY: return "Buy a development card";
    case A.DEV: return `Play ${DEV[arg].toLowerCase()}`;
    case A.TRADE: return phase === P.RECV ? `Take ${RES[arg]}` : `Trade away ${RES[arg]}`;
    case A.ROBBER: return `Robber to ${hexName(arg)}`;
    case A.STEAL: return "Steal a card";
    case A.DISCARD: return `Discard ${RES[arg]}`;
    default: return "End turn";
  }
}

/** The log as [turn, seat, text] lines: payments and gains are folded into what caused them. */
function lines(entries) {
  const out = [];
  let spent = null;
  for (let i = 0; i < entries.length; i++) {
    const [turn, [type, p, target, a, b]] = entries[i];
    const say = text => out.push([turn, p, text]);
    const fold = kind => {
      const h = [0, 0, 0, 0, 0];
      let j = i;
      while (j < entries.length && entries[j][1][0] === kind && entries[j][1][1] === p) { h[entries[j][1][3]] += entries[j][1][4]; j++; }
      i = j - 1;
      return h;
    };
    const who = p == null ? "" : name(p, true), V = x => `${who} ${verb(p, x)}`;
    if (type === E.SPEND) { spent = fold(E.SPEND); continue; }
    if (type === E.GAIN) {
      const h = fold(E.GAIN);
      const trade = spent && entries[i - 1][1][0] === E.SPEND;
      say(trade ? `${V("trade")} ${pile(spent)} for ${pile(h)}` : `${V("take")} ${pile(h)}`);
    } else if (type === E.DISCARD) say(`${V("discard")} ${pile(fold(E.DISCARD))}`);
    else if (type === E.SETTLE) say(`${V("build")} a settlement at ${corner(a) || "the coast"}`);
    else if (type === E.CITY) say(`${V("build")} a city at ${corner(a) || "the coast"}`);
    else if (type === E.ROAD) say(`${V("build")} a road`);
    else if (type === E.DICE) say(`${V("roll")} ${a}`);
    else if (type === E.ROBBER) say(`${V("move")} the robber to ${hexName(a)}`);
    else if (type === E.STEAL) say(`${V("steal")} ${a == null ? "a card" : RES[a]} from ${name(target)}`);
    else if (type === E.BUY) say(`${V("buy")} a development card${a == null ? "" : `: ${DEV[a].toLowerCase()}`}`);
    else if (type === E.DEV) say(`${V("play")} ${DEV[a].toLowerCase()}`);
    else if (type === E.MONO) say(b ? `${V("take")} all ${b} ${RES[a]} from ${name(target)}` : `${V("find")} no ${RES[a]} to take`);
    else if (type === E.LONGEST) out.push([turn, p, p == null ? "Nobody holds the longest road now" : `${V("take")} the longest road, 2 points`]);
    else if (type === E.ARMY) say(`${V("take")} the largest army, 2 points`);
    else if (type === E.OVER) out.push([turn, p, p == null ? "The move limit ends the game: no winner" : `${V("win")} the game`]);
    spent = null;
  }
  return out;
}

// ---- drawing the page

let view = null;      // what is on screen: the live game or one position of a replay

function liveView() {
  return live && live.game ? {...live, log, insight: live.insight} : null;
}

function replayView() {
  const {data, i} = replay, f = data.frames[i];
  const events = [], thought = data.insight.find(t => t.ply === i);
  for (let k = 1; k <= i; k++) for (const e of data.frames[k].events) events.push([data.frames[k - 1].at.turn, e]);
  return {
    game: "replay" + data.id, me: data.me, players: data.players, board: data.board, at: f.at, legal: [], log: events, replay: true,
    seed: data.seed, ply: i,
    insight: {chance: data.chance, last: thought ? {...thought, top: thought.top.slice(0, 5)} : null, hint: null},
  };
}

function render() {
  const old = view;
  view = replay ? replayView() : liveView();
  const v = view;
  for (const k of ["insight", "count"]) $(k).setAttribute("aria-pressed", on[k]);
  $("count").hidden = !!(v && v.me == null) || !!replay;
  for (const id of ["seats", "bank", "log", "dock"]) $(id).hidden = !v;
  $("race").replaceChildren();
  if (!v) { $("thoughts").hidden = true; return; }

  if (drawnBoard !== v.game) before = null;
  const spots = placeMoves();
  const thought = shownThought();
  $("board").replaceChildren(
    drawLand(v.board), drawTokens(v.board, v.at.dice), drawPieces(v.at, before),
    ...(spots ? [drawSpots(...spots)] : []), ...(thought ? [drawFlags(thought)] : []));
  if (!old || before !== v.at) before = v.at;
  drawnBoard = v.game;

  const roll = v.at.dice || v.log.findLast(e => e[1][0] === E.DICE)?.[1][3];
  $("dice").hidden = !roll;
  $("dice").replaceChildren(el("b", {title: "The last roll"}, String(roll)));
  drawRace(); drawSeats(); drawLog(); drawInsight(thought); drawDock();
  if (atEnd) $("log").scrollTop = $("log").scrollHeight;
}

const points = p => view.at.players[p].total_vp ?? view.at.players[p].vp;

function drawRace() {
  $("race").replaceChildren(...[0, 1].map(p => {
    const n = points(p);
    return el("div", {class: `scale s${p}`}, el("span", {class: "who"}, title(p)),
      el("span", {class: "bar", role: "img", "aria-label": `${n} of ${meta.rules.vp_to_win} points`},
        ...Array.from({length: meta.rules.vp_to_win}, (_, i) => el("i", {class: i < n ? "on" : ""}))),
      el("b", {}, String(n)));
  }));
}

const resources = h => h.map((n, r) => el("span", {class: "res", title: cap(RES[r])}, icon(RES[r]), String(n)));

function drawSeats() {
  const v = view, first = v.me == null ? 0 : 1 - v.me;
  $("seats").replaceChildren(...[first, 1 - first].map(p => {
    const d = v.at.players[p];
    const has = [v.at.longest === p && "longest road", v.at.army === p && "largest army"].filter(Boolean).join(" and ");
    const hand = p === v.me && !v.replay ? null : d.hand || (on.count && v.counted) || null;
    return el("div", {class: `seat s${p}`}, el("h3", {}, title(p)),
      v.at.current === p && !v.at.over ? el("span", {class: "turn"}, "Moving") : el("span"),
      el("p", {}, `${count(d.cards, "card")}, ${count(d.dev, "development card")}`),
      el("p", {}, `${count(d.knights, "knight")} played, road of ${d.road}`),
      has ? el("p", {}, el("b", {}, `Holds the ${has}`)) : null,
      hand ? el("div", {class: "cards"}, ...resources(hand)) : null,
      hand && d.devs && d.dev ? el("p", {}, "Holds " + d.devs.map((n, k) => n ? `${DEV[k].toLowerCase()}${n > 1 ? ` ×${n}` : ""}` : null).filter(Boolean).join(", ")) : null);
  }));
  $("bank").replaceChildren(el("h3", {}, "Bank"), ...resources(v.at.bank),
    el("span", {class: "res", title: "Development cards left"}, icon("dev"), String(v.at.deck)));
}

let logKey = "", atEnd = true;       // atEnd: the log follows the game until one scrolls up
function drawLog() {
  const v = view, key = `${v.game} ${v.log.length}`;
  if (key === logKey) return;
  logKey = key;
  const box = $("log"), out = [];
  let turn = null;
  for (const [t, p, text] of lines(v.log)) {
    if (t !== turn) { out.push(el("h3", {}, `Turn ${t + 1}`)); turn = t; }
    out.push(el("p", {class: p == null ? "" : `s${p}`}, text));
  }
  if (v.seed != null) out.push(el("p", {class: "note"}, `Board number ${v.seed}`));
  if (!out.length) out.push(el("p", {class: "note"}, "Moves are listed here."));
  box.replaceChildren(...out);
}
$("log").addEventListener("scroll", e => { const b = e.target; atEnd = b.scrollTop + b.clientHeight > b.scrollHeight - 30; });
new ResizeObserver(() => { if (atEnd) $("log").scrollTop = $("log").scrollHeight; }).observe($("log"));

/** The thought whose moves are lettered on the board: a hint, or the bot's latest. */
function shownThought() {
  const i = view.insight;
  return on.insight && i ? i.hint || i.last : null;
}

function drawInsight(t) {
  const box = $("thoughts"), v = view, i = v.insight;
  box.hidden = !on.insight || !i;
  if (box.hidden) return;
  const seat = v.me != null ? 1 - v.me : v.players[0] === "greedy" ? 1 : 0;   // whose chance is drawn
  const pts = i.chance.map(([ply, p]) => [ply, seat === 0 ? p : 1 - p]);
  const upto = v.replay ? pts.filter(p => p[0] <= v.ply) : pts;
  const now = upto.length ? upto[upto.length - 1][1] : null;
  const live = v.me != null && !v.at.over && !v.replay;
  const out = [el("div", {class: "chance"}, el("h3", {}, `${v.me == null ? title(seat) : "Bot"}: chance to win`),
    el("b", {id: "chance-now"}, now == null ? "" : pct(now))), plot(pts, now)];
  if (live) out.push(el("small", {}, "The bot's network, judging from what you can see at each of your moves."));
  if (i.hint) out.push(el("h3", {}, i.hint.top.length ? "Hint for your move" : `Hint: ${moveName(v.at.phase, ...i.hint.move)}`), ...moves(i.hint, true));
  else if (i.last) {
    const word = v.replay ? "is choosing" : "last searched";
    out.push(el("h3", {}, `${title(i.last.seat)} ${word}, turn ${i.last.turn + 1}`), ...moves(i.last, false));
  } else if (!v.replay) out.push(el("small", {}, "The bot's thoughts appear after its first searched move."));
  if (v.legal.length > 1 && !i.hint) {
    const busy = i.hint_wanted;
    out.push(el("button", {id: "hint", disabled: busy, onclick: () => post("hint", {game: v.game, ply: v.ply})},
      busy ? "Looking for a hint…" : "Hint for my move"));
  }
  box.replaceChildren(...out);
}

function moves(t, hint) {
  const flag = (i, up) => { for (const f of document.querySelectorAll(`[data-flag="${i}"]`)) f.classList.toggle("on", up); };
  const list = el("ol", {class: "moves"}, ...t.top.map(([type, arg, share, q], i) => {
    const li = el("li", {class: type === t.move[0] && arg === t.move[1] ? "played" : "", title: q == null ? null : `Wins ${pct(q)} by the search`,
      onmouseenter: () => flag(i, true), onmouseleave: () => flag(i, false)},
      el("i", {}, "ABCDE"[i]), el("span", {}, moveName(t.phase, type, arg)), el("span", {}, pct(share)));
    li.style.setProperty("--share", share);
    return li;
  }));
  const chosen = hint ? "suggests" : "plays";
  let check = "";
  if (t.check && t.check.changed) {
    check = t.check.from ? ` The move check changed its move from “${moveName(t.phase, ...t.check.from)}”.` : " The move check changed its move.";
  } else if (t.check) check = " The move check kept its move.";
  if (!t.top.length) return [];              // one legal move: nothing was searched
  return [list, el("small", {}, `Share of ${t.sims.toLocaleString("en")} simulations, ${t.seconds.toFixed(1)} s. In bold, what it ${chosen}.${check}`)];
}

function plot(pts, now) {
  const W = 304, H = 88, T = 6, B = 82, R = W - 34;
  const last = Math.max(40, pts.length ? pts[pts.length - 1][0] : 0);
  const X = n => R * n / last, Y = p => B - (B - T) * p;
  const svg = el("svg", {id: "plot", viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": now == null ? "No estimate yet" : `Chance to win over the game, now ${pct(now)}`});
  for (const [p, label] of [[1, "100%"], [.5, "50%"], [0, "0%"]]) {
    svg.append(el("line", {class: "mid", x1: 0, x2: R, y1: Y(p), y2: Y(p)}), el("text", {x: R + 5, y: Y(p) + 4}, label));
  }
  if (!pts.length) return svg;
  svg.append(el("polyline", {class: "curve", points: pts.map(([n, p]) => `${X(n).toFixed(1)},${Y(p).toFixed(1)}`).join(" ")}));
  const rule = el("line", {class: "at", y1: T, y2: B}), dot = el("circle", {r: 4.5});
  const mark = k => {
    const [n, p] = pts[k];
    for (const a of ["x1", "x2"]) rule.setAttribute(a, X(n));
    dot.setAttribute("cx", X(n)); dot.setAttribute("cy", Y(p));
    const label = $("chance-now");
    if (label) label.textContent = pct(p);
  };
  svg.append(rule, dot);
  const home = () => { let k = pts.length - 1; if (view.replay) while (k && pts[k][0] > view.ply) k--; return k; };
  const near = e => {
    const box = svg.getBoundingClientRect(), n = (e.clientX - box.left) / box.width * W / R * last;
    let k = 0;
    pts.forEach((q, j) => { if (Math.abs(q[0] - n) < Math.abs(pts[k][0] - n)) k = j; });
    return k;
  };
  svg.addEventListener("pointermove", e => mark(near(e)));
  svg.addEventListener("pointerleave", () => mark(home()));
  svg.addEventListener("click", e => { if (view.replay) seek(pts[near(e)][0]); });
  mark(home());
  return svg;
}

// ---- the person's move

const args = type => view.legal.filter(m => m[0] === type).map(m => m[1]);
const can = type => view.legal.some(m => m[0] === type);

/** [type, args] to light up on the board, or null. */
function placeMoves() {
  if (!view.legal.length || sending) return null;
  const type = {[P.ROBBER]: A.ROBBER, [P.ROADS]: A.ROAD}[view.at.phase]
    ?? (view.at.phase === P.SETUP ? view.legal[0][0] : tool);
  return [A.ROAD, A.SETTLE, A.CITY, A.ROBBER].includes(type) && can(type) ? [type, args(type)] : null;
}

function promptText() {
  const v = view, p = v.at.phase;
  if (v.at.over) {
    if (v.at.winner == null) return "The move limit ended the game. Nobody wins.";
    return `${name(v.at.winner, true)} ${verb(v.at.winner, "win")}, ${points(v.at.winner)} to ${points(1 - v.at.winner)}.`;
  }
  if (v.replay) return `Move ${v.ply} of ${replay.data.frames.length - 1}`;
  if (v.error) return v.error;
  if (!v.legal.length) {
    if (v.mode === "watch" && v.paused) return "Paused";
    return `${title(v.at.decider)} is thinking`;
  }
  const mine = v.at.players[v.me];
  switch (p) {
    case P.SETUP: return can(A.SETTLE) ? `Place your ${mine.left[1] === 5 ? "first" : "second"} settlement.` : "Place a road beside it.";
    case P.ROLL: return "Your turn. Roll the dice.";
    case P.DISCARD: return `A 7: discard ${count(mine.discard, "card")} from your hand.`;
    case P.ROBBER: return "Move the robber.";
    case P.ROADS: return "Place a free road.";
    case P.YOP: return "Take a card from the bank.";
    case P.MONO: return "Which resource do you take from the bot?";
    case P.RECV: return "Take a card in return.";
  }
  return {[A.ROAD]: "Choose where the road goes.", [A.SETTLE]: "Choose where to settle.", [A.CITY]: "Choose a settlement to turn into a city.",
    trade: "Choose what to give and what to take."}[tool] || "Your turn. Build, trade or end it.";
}

function drawDock() {
  const v = view, watching = v.replay || v.mode === "watch";
  const thinking = !v.replay && !v.at.over && !v.legal.length && !v.error && !(v.mode === "watch" && v.paused);
  $("prompt").textContent = promptText();
  $("prompt").classList.toggle("busy", thinking);
  $("hand").hidden = $("actions").hidden = watching;
  $("player").hidden = !watching;
  $("panel").hidden = true;
  if (watching) return drawPlayer();
  drawHand(); drawPanel(); drawActions();
}

function drawHand() {
  const v = view, mine = v.at.players[v.me], discarding = v.at.phase === P.DISCARD && v.legal.length;
  const out = mine.hand.map((n, r) => {
    const label = [icon(RES[r]), el("b", {}, String(discarding ? n - picks[r] : n)), el("small", {}, cap(RES[r]))];
    if (!discarding) return el("div", {class: `card r${r}${n ? "" : " none"}`}, ...label);
    const left = mine.discard - picks.reduce((a, b) => a + b);
    return el("button", {class: `card r${r} can`, disabled: n <= picks[r] || !left, "data-discard": r,
      onclick: () => { picks[r]++; render(); }}, ...label);
  });
  const devs = mine.devs.map((n, k) => {
    if (!n) return null;
    const ok = v.legal.some(m => m[0] === A.DEV && m[1] === k) && [P.ROLL, P.MAIN].includes(v.at.phase);
    const note = k === 1 ? "1 point each" : ok ? "Can be played" : mine.fresh[k] === n ? "Next turn" : "Not now";
    return el("button", {class: `card${ok ? " can" : ""}`, "aria-pressed": card === k, "data-dev": k,
      onclick: () => { card = card === k ? null : k; tool = null; render(); }},
      icon("dev"), el("span", {}, `${DEV[k]}${n > 1 ? ` ×${n}` : ""}`), el("small", {}, note));
  }).filter(Boolean);
  $("hand").replaceChildren(...out, ...(devs.length ? [el("span", {class: "gap"}), ...devs] : []));
}

function drawPanel() {
  const v = view, box = $("panel"), mine = v.at.players[v.me];
  const show = (...kids) => { box.hidden = false; box.replaceChildren(...kids.filter(Boolean)); };
  const choose = (label, ok, chosen, pick, r) => el("button", {class: `card r${r}`, disabled: !ok, "aria-pressed": chosen, onclick: pick},
    icon(RES[r]), el("span", {}, cap(RES[r])), el("small", {}, label));
  if (!v.legal.length) return;
  if (v.at.phase === P.DISCARD) {
    const n = picks.reduce((a, b) => a + b);
    return show(el("p", {}, n ? `To discard: ${pile(picks)}.` : "Click the cards you give up."),
      el("button", {disabled: !n, onclick: () => { picks = [0, 0, 0, 0, 0]; render(); }}, "Start over"),
      el("button", {class: "main", id: "discard", disabled: n !== mine.discard, onclick: () =>
        send(picks.flatMap((k, r) => Array(k).fill([A.DISCARD, r])))}, `Discard ${mine.discard}`));
  }
  if ([P.YOP, P.MONO, P.RECV].includes(v.at.phase)) {
    const type = v.at.phase === P.RECV ? A.TRADE : A.DEV;
    return show(el("div", {class: "group"}, ...RES.map((_, r) =>
      choose(v.at.phase === P.MONO ? "take all" : `${v.at.bank[r]} in bank`, args(type).includes(r), false, () => send([[type, r]]), r))));
  }
  if (tool === "trade" && can(A.TRADE)) {
    const from = args(A.TRADE);
    if (!from.includes(give)) give = from.length === 1 ? from[0] : null;
    if (get === give || (get != null && !v.at.bank[get])) get = null;
    const ready = give != null && get != null;
    return show(
      el("div", {class: "group", id: "give"}, el("h3", {}, "Give"), ...from.map(r =>
        choose(`${v.rates[r]} for 1`, true, give === r, () => { give = r; render(); }, r))),
      el("div", {class: "group", id: "get"}, el("h3", {}, "Take"), ...RES.map((_, r) => r === give ? null :
        choose(`${v.at.bank[r]} in bank`, v.at.bank[r] > 0, get === r, () => { get = r; render(); }, r)).filter(Boolean)),
      el("button", {class: "main", id: "trade-go", disabled: !ready, onclick: () => send([[A.TRADE, give], [A.TRADE, get]])},
        ready ? `Trade ${v.rates[give]} ${RES[give]} for 1 ${RES[get]}` : "Trade"));
  }
  if (card != null && mine.devs[card]) {
    const ok = v.legal.some(m => m[0] === A.DEV && m[1] === card);
    return show(el("p", {}, DEV_TEXT[card]), card === 1 ? null :
      el("button", {class: "main", id: "play-dev", disabled: !ok, onclick: () => send([[A.DEV, card]])}, `Play ${DEV[card].toLowerCase()}`));
  }
}

function drawActions() {
  const v = view, left = v.at.players[v.me].left, main = v.at.phase === P.MAIN;
  const pick = (type, label, n) => el("button", {"data-tool": type, disabled: !main || !can(type), "aria-pressed": tool === type,
    title: `${count(n, "piece")} left`, onclick: () => { tool = tool === type ? null : type; card = null; render(); }}, label, pay(type));
  if (v.at.over) {
    $("actions").replaceChildren(
      el("button", {class: "main", onclick: openNew}, "New game"),
      v.saved ? el("button", {id: "review", onclick: () => openReplay(v.saved)}, "Step through this game") : null);
    return;
  }
  $("actions").replaceChildren(...[
    v.at.phase === P.ROLL ? el("button", {class: "main", id: "roll", disabled: !can(A.ROLL), onclick: () => send([[A.ROLL, 0]])}, "Roll the dice") : null,
    pick(A.ROAD, "Road", left[0]), pick(A.SETTLE, "Settlement", left[1]), pick(A.CITY, "City", left[2]),
    el("button", {id: "buy", disabled: !main || !can(A.BUY), title: `${v.at.deck} left`, onclick: () => send([[A.BUY, 0]])}, "Development card", pay(A.BUY)),
    el("button", {id: "trade", disabled: !main || !can(A.TRADE), "aria-pressed": tool === "trade",
      onclick: () => { tool = tool === "trade" ? null : "trade"; card = null; render(); }}, "Trade with bank"),
    el("button", {id: "end", class: "end" + (can(A.END) ? " main" : ""), disabled: !can(A.END), onclick: () => send([[A.END, 0]])}, "End turn"),
  ].filter(Boolean));
}

async function send(moves) {
  if (sending || !live) return;
  sending = true;
  try {
    await call("act", {game: live.game, ply: live.ply, moves});
    banner("");
    tool = card = give = get = null;
    picks = [0, 0, 0, 0, 0];
  } catch (e) {
    banner(`That move was not played: ${e.message}.`);
  }
  sending = false;
  refresh();
}

async function post(path, body) {
  try { await call(path, body); banner(""); return true; } catch (e) { banner(cap(e.message) + "."); return false; }
}

// ---- watching and replaying

const SPEEDS = [["Slow", 2], ["Normal", .8], ["Fast", .2]];

function drawPlayer() {
  const v = view, box = $("player"), speed = Number(keep.get("speed", .8));
  const speeds = act => SPEEDS.map(([label, s]) => el("button", {"aria-pressed": speed === s, onclick: () => { keep.set("speed", s); act(s); render(); }}, label));
  if (!v.replay) {
    const w = o => post("watch", {game: v.game, ...o});
    if (v.at.over) {
      box.replaceChildren(el("div", {class: "controls"}, el("button", {class: "main", onclick: openNew}, "New game"),
        v.saved ? el("button", {id: "review", onclick: () => openReplay(v.saved)}, "Step through this game") : null));
      return;
    }
    box.replaceChildren(el("div", {class: "controls"},
      el("button", {id: "pause", class: "main", onclick: () => w({paused: !v.paused})}, v.paused ? "Continue" : "Pause"),
      el("button", {id: "step", onclick: () => w({step: true})}, "One move"), el("span", {class: "gap"}),
      ...speeds(s => w({delay: s}))));
    return;
  }
  const end = replay.data.frames.length - 1, focus = document.activeElement?.id;
  box.replaceChildren(
    el("input", {type: "range", id: "seek", min: 0, max: end, value: v.ply, "aria-label": "Move", oninput: e => seek(+e.target.value)}),
    el("div", {class: "controls"},
      el("button", {id: "first", disabled: !v.ply, onclick: () => seek(0)}, "Start"),
      el("button", {id: "back", disabled: !v.ply, onclick: () => seek(v.ply - 1)}, "Back"),
      el("button", {id: "run", class: "main", disabled: v.ply === end, onclick: () => run(!replay.playing)}, replay.playing ? "Pause" : "Play"),
      el("button", {id: "next", disabled: v.ply === end, onclick: () => seek(v.ply + 1)}, "Next"),
      el("button", {id: "last", disabled: v.ply === end, onclick: () => seek(end)}, "End"), el("span", {class: "gap"}),
      ...speeds(() => { if (replay.playing) run(true); }), el("span", {class: "gap"}),
      el("button", {id: "leave", onclick: leaveReplay}, "Close replay")));
  if (focus) $(focus)?.focus();
}

function seek(i, playing = false) {
  if (!playing) run(false);
  const from = replay.i;
  replay.i = Math.max(0, Math.min(replay.data.frames.length - 1, i));
  if (Math.abs(replay.i - from) > 1) before = null;      // a jump: nothing on the board is "new"
  if (replay.i === replay.data.frames.length - 1) run(false);
  render();
}
function run(yes) {
  clearInterval(replay.timer);
  replay.playing = yes;
  if (yes) replay.timer = setInterval(() => seek(replay.i + 1, true), 1000 * Number(keep.get("speed", .8)));
  render();
}
async function openReplay(id) {
  try {
    const data = await call("replay?id=" + encodeURIComponent(id));
    if (replay) clearInterval(replay.timer);
    replay = {data, i: 0, playing: false};
    history.replaceState(null, "", "#" + id);
    $("saved").close();
    banner("");
    render();
  } catch (e) { $("saved").close(); banner(`The replay did not open: ${e.message}.`); }
}
function leaveReplay() {
  clearInterval(replay.timer);
  replay = null;
  history.replaceState(null, "", "/");
  render();
  if (!live?.game) openNew();
}
document.addEventListener("keydown", e => {
  if (!replay || document.querySelector("dialog[open]") || e.target.matches("input")) return;
  const to = {ArrowLeft: replay.i - 1, ArrowRight: replay.i + 1, Home: 0, End: 1e9}[e.key];
  if (to !== undefined) { e.preventDefault(); seek(to); }
});

async function openSaved() {
  const box = $("games");
  box.replaceChildren("Loading…");
  $("saved").showModal();
  try {
    const games = await call("games");
    const who = (g, p) => g.me === p ? "You" : g.players[p] === "greedy" ? "Greedy bot" : `Bot (${g.players[p]})`;
    box.replaceChildren(...games.map(g => {
      const w = g.winner ?? 0, end = g.winner == null ? "drew with" : who(g, w) === "You" ? "beat" : "beats";
      return el("button", {"data-game": g.id, onclick: () => openReplay(g.id)},
        el("span", {}, `${who(g, w)} ${end} ${who(g, 1 - w).replace("You", "you")}`), el("b", {}, `${g.vp[w]} to ${g.vp[1 - w]}`),
        el("small", {}, `${g.saved}, ${g.turns + 1} turns`), el("small", {}, `Board ${g.seed}`));
    }));
    if (!games.length) box.replaceChildren(el("p", {}, "No games yet. A game is saved when it ends."));
  } catch (e) { box.replaceChildren(el("p", {class: "warn"}, `The list did not load: ${e.message}.`)); }
}

// ---- starting a game

const form = $("new").querySelector("form");
function formChanged() {
  const mode = form.elements.mode.value;
  for (const f of form.querySelectorAll("[data-mode]")) f.hidden = f.dataset.mode !== mode;
}
function openNew() {
  $("replace").hidden = !live?.game || live.at.over;
  $("new-error").hidden = true;
  formChanged();
  if (!$("new").open) $("new").showModal();
}
form.addEventListener("change", formChanged);
form.addEventListener("submit", async e => {
  if (e.submitter?.value !== "start") return;
  e.preventDefault();
  const f = form.elements, seed = f.seed.value.trim(), body = {mode: f.mode.value, strength: f.strength.value};
  const fail = text => { $("new-error").textContent = text; $("new-error").hidden = false; };
  if (seed && !/^\d{1,15}$/.test(seed)) return fail("The board number is made of digits only, at most 15.");
  body.seed = seed ? Number(seed) : null;
  if (body.mode === "play") body.seat = f.seat.value === "" ? null : Number(f.seat.value);
  else body.opponent = f.opponent.value === "same" ? body.strength : f.opponent.value;
  $("start").disabled = true;
  try {
    await call("new", body);
    if (replay) { clearInterval(replay.timer); replay = null; history.replaceState(null, "", "/"); }
    tool = card = give = get = null;
    picks = [0, 0, 0, 0, 0];
    banner("");
    await refresh();
    if (body.mode === "watch") post("watch", {game: live.game, delay: Number(keep.get("speed", .8))});
    $("new").close();
  } catch (err) { fail(`The game did not start: ${err.message}.`); }
  $("start").disabled = false;
});

// ---- keeping up with the server

async function fetchState(wait, signal) {
  const q = new URLSearchParams({insight: +on.insight, count: +on.count});
  if (live?.game) { q.set("game", live.game); q.set("log", log.length); }
  if (wait && live) q.set("rev", live.rev);
  const s = await call("state?" + q, null, signal);
  if (s.game) log = log.slice(0, s.log_from).concat(s.log);
  if (live && (s.game !== live.game || s.ply !== live.ply)) {     // moved on, perhaps in another tab
    tool = card = give = get = null;
    picks = [0, 0, 0, 0, 0];
  }
  const same = wait && live && s.rev === live.rev;               // the long request ran out
  live = s;
  if (offline) { offline = false; banner(""); }
  if (!replay && !same) {
    try { render(); } catch (e) { console.error(e); banner("This page failed to draw the game. Reload it."); }
  }
}

/** One long request at a time, replaced when something is wanted at once. */
async function refresh() {
  poll?.abort();
  const mine = poll = new AbortController();
  let wait = false;
  while (mine === poll && !document.hidden) {
    try {
      await fetchState(wait, mine.signal);
      if (!wait && mine === poll) { wait = true; loop(mine); return; }
    } catch (e) {
      if (e.name === "AbortError") return;
      lost(e);
      await new Promise(r => setTimeout(r, 2000));
    }
  }
}
async function loop(mine) {
  while (mine === poll && !document.hidden) {
    try { await fetchState(true, mine.signal); } catch (e) {
      if (e.name === "AbortError" || mine !== poll) return;
      lost(e);
      if (e.status === 403) return;
      await new Promise(r => setTimeout(r, 2000));
    }
  }
}
function lost(e) {
  offline = true;
  banner(e.status ? cap(e.message) + "." : "The server does not answer. Start tools/web.py again, then reload this page.");
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && meta) refresh(); });

const THEMES = {auto: "System colors", light: "Light", dark: "Dark"};
function theme(t) {
  if (t === "auto") delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = t;
  $("theme").textContent = THEMES[t];
  $("theme").title = "Colors: system, light or dark";
  keep.set("theme", t);
}
$("theme").addEventListener("click", () => {
  const all = Object.keys(THEMES);
  theme(all[(all.indexOf(keep.get("theme", "auto")) + 1) % all.length]);
});
for (const k of ["insight", "count"]) $(k).addEventListener("click", () => {
  on[k] = !on[k];
  keep.set(k, on[k] ? "1" : "0");
  if (replay) render();
  refresh();
});
$("open-new").addEventListener("click", openNew);
$("open-saved").addEventListener("click", openSaved);

(async () => {
  theme(THEMES[keep.get("theme", "auto")] ? keep.get("theme", "auto") : "auto");
  try {
    meta = await call("meta");
    await refresh();
    const id = location.hash.slice(1);
    if (/^[A-Za-z0-9-]{1,80}$/.test(id)) await openReplay(id);
    else if (!live?.game) openNew();
  } catch (e) { lost(e); }
})();
