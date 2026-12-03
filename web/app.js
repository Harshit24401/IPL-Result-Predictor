// IPL match predictor UI. Plain JavaScript: it only calls the JSON API, and every
// number it shows comes from the API (the model card reads artifacts/metrics.json).

const TEAM_COLOURS = {
  CSK: ["#f9cd05", "#16261c"], MI: ["#004ba0", "#fff"], RCB: ["#c8102e", "#fff"],
  KKR: ["#3a225d", "#fff"], SRH: ["#f26522", "#16261c"], RR: ["#e4007c", "#fff"],
  DC: ["#17479e", "#fff"], PBKS: ["#dd1f2d", "#fff"], GT: ["#1b2133", "#fff"], LSG: ["#00a9e0", "#16261c"],
};

const FEATURE_LABELS = {
  elo_diff: ["Team rating gap (Elo)", (v) => signed(v, 0)],
  form_diff: ["Last-5 win rate gap", pctGap],
  season_winpct_diff: ["This-season win rate gap", pctGap],
  h2h_team1_winpct: ["Team 1's head-to-head win rate", (v) => pct(v)],
  venue_winpct_diff: ["Win rate gap at this ground", pctGap],
  is_home_team1: ["Team 1 at home", yesNo],
  is_home_team2: ["Team 2 at home", yesNo],
  toss_won_team1: ["Team 1 won the toss", yesNo],
  toss_bat: ["Toss winner bats first", yesNo],
  venue_chase_winpct: ["Chasing side wins here", (v) => pct(v)],
  xi_bat_diff: ["Batting strength gap (top 7, runs)", (v) => signed(v, 1)],
  xi_bowl_diff: ["Bowling strength gap (top 5, runs saved)", (v) => signed(v, 1)],
  xi_exp_diff: ["Experience gap (median IPL matches)", (v) => signed(v, 0)],
  nrr_diff: ["Net run rate gap (last 10)", (v) => signed(v, 2)],
  xi_bat_recent_diff: ["Recent batting form gap", (v) => signed(v, 1)],
  xi_bowl_recent_diff: ["Recent bowling form gap", (v) => signed(v, 1)],
};

const BASELINE_LABELS = {
  toss_winner: "Toss winner wins", higher_elo: "Higher-rated team wins",
  better_form: "Better recent form wins", home_team: "Home team wins", coin_flip: "Coin flip",
};

function pct(v) { return `${Math.round(v * 100)}%`; }
function pctGap(v) { return `${v > 0 ? "+" : ""}${Math.round(v * 100)} pts`; }
function signed(v, d) { return `${v > 0 ? "+" : ""}${v.toFixed(d)}`; }
function yesNo(v) { return v >= 0.5 ? "Yes" : "No"; }

const $ = (sel, root = document) => root.querySelector(sel);
const DEBUTANT = { player_id: "debutant", name: "Uncapped debutant", matches: 0 };

const state = { teams: [], squads: {}, xi: { 1: [], 2: [] }, impact: { 1: "", 2: "" } };

async function api(path, options) {
  const res = await fetch(path, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    const msg = Array.isArray(d) ? d.map((e) => e.msg.replace(/^Value error, /, "")).join("; ") : d;
    throw new Error(msg || `Request failed (${res.status})`);
  }
  return body;
}

function option(value, text) {
  const o = document.createElement("option");
  o.value = value;
  o.textContent = text;
  return o;
}

function fillSelect(select, items, placeholder) {
  select.replaceChildren(option("", placeholder), ...items.map(([v, t]) => option(v, t)));
}

// ---------------- setup ----------------
async function init() {
  const [teams, venues] = await Promise.all([api("/api/teams"), api("/api/venues")]);
  state.teams = teams;
  const teamItems = teams.map((t) => [t.code, t.name]);
  fillSelect($("#team1"), teamItems, "Choose team");
  fillSelect($("#team2"), teamItems, "Choose team");
  fillSelect($("#venue"), venues.map((v) => [v, v]), "Choose venue");
  for (const side of [1, 2]) {
    $(`#team${side}`).addEventListener("change", () => onTeamChange(side));
    $(`#xi-${side} .impact select`).addEventListener("change", (e) => {
      state.impact[side] = e.target.value;
      renderXI(side);
    });
  }
  for (const id of ["venue", "toss_winner", "toss_decision"]) $(`#${id}`).addEventListener("change", validate);
  $("#setup").addEventListener("submit", onPredict);
  renderXI(1);
  renderXI(2);
  loadModelCard();
}

function teamName(code) {
  return state.teams.find((t) => t.code === code)?.name ?? code;
}

async function onTeamChange(side) {
  const code = $(`#team${side}`).value;
  const box = $(`#xi-${side}`);
  box.style.setProperty("--team", code ? TEAM_COLOURS[code][0] : "");
  $(`#xi-${side}-title`).firstChild.textContent = code ? `${teamName(code)} XI` : `Team ${side} XI`;
  state.xi[side] = [];
  state.impact[side] = "";
  if (code) {
    const squad = await api(`/api/teams/${code}/squad`);
    state.squads[code] = squad;
    const imp = squad.find((p) => p.is_last_impact);
    state.xi[side] = squad.filter((p) => p.in_last_xi && p !== imp).slice(0, 11);
    state.impact[side] = imp ? imp.player_id : "";
  }
  updateToss();
  renderXI(side);
}

function updateToss() {
  const t1 = $("#team1").value, t2 = $("#team2").value;
  const sel = $("#toss_winner");
  const keep = sel.value;
  fillSelect(sel, [t1, t2].filter(Boolean).map((c) => [c, teamName(c)]), "Choose team");
  if ([t1, t2].includes(keep)) sel.value = keep;
}

function usedIds() {
  return new Set([...state.xi[1], ...state.xi[2]].map((p) => p.player_id)
    .concat([state.impact[1], state.impact[2]]).filter((id) => id && id !== "debutant"));
}

function renderXI(side) {
  const box = $(`#xi-${side}`);
  const code = $(`#team${side}`).value;
  const xi = state.xi[side];

  const title = $(`#xi-${side}-title`);
  title.querySelector(".count")?.remove();
  const count = document.createElement("span");
  count.className = `count${xi.length === 11 ? "" : " short"}`;
  count.textContent = `${xi.length}/11`;
  title.append(count);

  const list = $(".players", box);
  list.replaceChildren(...xi.map((p, i) => {
    const li = document.createElement("li");
    const row = document.createElement("div");
    const name = document.createElement("span");
    name.textContent = p.name;
    const exp = document.createElement("span");
    exp.className = "exp";
    exp.textContent = p.player_id === "debutant" ? "no IPL record" : `${p.matches} IPL matches`;
    name.append(exp);
    const rm = document.createElement("button");
    rm.type = "button";
    rm.textContent = "×";
    rm.setAttribute("aria-label", `Remove ${p.name}`);
    rm.addEventListener("click", () => { xi.splice(i, 1); renderXI(side); });
    row.append(name, rm);
    li.append(row);
    return li;
  }));

  renderAdd(side, code);

  // Impact Player: anyone from the squad not already picked.
  const used = usedIds();
  const squad = code ? state.squads[code] ?? [] : [];
  const impSel = $(".impact select", box);
  fillSelect(impSel, squad.filter((p) => !used.has(p.player_id) || p.player_id === state.impact[side])
    .map((p) => [p.player_id, p.name]), "None");
  impSel.value = state.impact[side];
  impSel.disabled = !code;

  validate();
}

function renderAdd(side, code) {
  const add = $(`#xi-${side} .add`);
  add.replaceChildren();
  if (!code || state.xi[side].length >= 11) return;

  const used = usedIds();
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", "Add player from squad");
  const squad = (state.squads[code] ?? []).filter((p) => !used.has(p.player_id));
  fillSelect(sel, squad.map((p) => [p.player_id, p.name]), "Add from this season's squad");
  sel.append(option("debutant", "Uncapped debutant"));
  sel.addEventListener("change", () => {
    const id = sel.value;
    if (!id) return;
    addPlayer(side, id === "debutant" ? DEBUTANT : squad.find((p) => p.player_id === id));
  });

  const search = document.createElement("input");
  search.type = "search";
  search.placeholder = "Or search any IPL player";
  search.setAttribute("aria-label", "Search any IPL player");
  const hits = document.createElement("ul");
  hits.className = "hits";
  let timer;
  search.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const q = search.value.trim();
      if (q.length < 2) { hits.replaceChildren(); return; }
      const found = (await api(`/api/players?q=${encodeURIComponent(q)}`)).filter((p) => !usedIds().has(p.player_id));
      hits.replaceChildren(...found.map((p) => {
        const li = document.createElement("li");
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = `${p.name} (${p.matches} matches)`;
        b.addEventListener("click", () => addPlayer(side, p));
        li.append(b);
        return li;
      }));
    }, 250);
  });
  add.append(sel, search, hits);
}

function addPlayer(side, p) {
  if (state.xi[side].length < 11) state.xi[side].push(p);
  renderXI(side);
}

function validate() {
  const t1 = $("#team1").value, t2 = $("#team2").value;
  let problem = "";
  if (!t1 || !t2) problem = "Choose both teams.";
  else if (t1 === t2) problem = "Pick two different teams.";
  else if (state.xi[1].length !== 11 || state.xi[2].length !== 11) problem = "Each side needs exactly 11 players.";
  else if (!$("#venue").value) problem = "Choose a venue.";
  else if (!$("#toss_winner").value) problem = "Choose who won the toss.";
  $("#predict").disabled = Boolean(problem);
  const err = $("#form-error");
  // Only show a message once both teams are chosen; before that the empty state explains it.
  err.hidden = !(problem && t1 && t2);
  err.textContent = problem;
  return !problem;
}

// ---------------- prediction ----------------
async function onPredict(e) {
  e.preventDefault();
  if (!validate()) return;
  const t1 = $("#team1").value, t2 = $("#team2").value;
  const btn = $("#predict");
  btn.disabled = true;
  btn.textContent = "Predicting…";
  try {
    const r = await api("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        team1: t1, team2: t2, venue: $("#venue").value,
        toss_winner: $("#toss_winner").value, toss_decision: $("#toss_decision").value,
        xi1: state.xi[1].map((p) => p.player_id), xi2: state.xi[2].map((p) => p.player_id),
        impact1: state.impact[1] || null, impact2: state.impact[2] || null,
      }),
    });
    showResult(r, t1, t2);
  } catch (err) {
    const box = $("#form-error");
    box.hidden = false;
    box.textContent = err.message;
  } finally {
    btn.textContent = "Predict winner";
    validate();
  }
}

function showResult(r, t1, t2) {
  $("#result-empty").hidden = true;
  $("#result").hidden = false;
  $("#winner-name").textContent = teamName(r.winner);
  const tug = $("#tug");
  tug.style.setProperty("--one", TEAM_COLOURS[t1][0]);
  tug.style.setProperty("--on-one", TEAM_COLOURS[t1][1]);
  tug.style.setProperty("--two", TEAM_COLOURS[t2][0]);
  tug.style.setProperty("--on-two", TEAM_COLOURS[t2][1]);
  $(".side.one", tug).style.flexBasis = `${r.team1_prob * 100}%`;
  $(".side.two", tug).style.flexBasis = `${r.team2_prob * 100}%`;
  $("#p1").textContent = pct(r.team1_prob);
  $("#p2").textContent = pct(r.team2_prob);
  $("#c1").textContent = t1;
  $("#c2").textContent = t2;
  const edge = Math.abs(r.team1_prob - 0.5);
  $("#caveat").textContent = edge < 0.05
    ? "Close to a coin flip: the model sees almost nothing separating these sides."
    : "A lean, not a certainty: on unseen matches this model is only a little better than chance (see below).";
  const rows = Object.entries(r.features).map(([k, v]) => {
    const [label, fmt] = FEATURE_LABELS[k] ?? [k, (x) => x.toFixed(2)];
    const tr = document.createElement("tr");
    const a = document.createElement("td");
    const b = document.createElement("td");
    a.textContent = label.replace("Team 1", teamName(t1)).replace("Team 2", teamName(t2));
    b.textContent = fmt(v);
    tr.append(a, b);
    return tr;
  });
  $("#feature-table tbody").replaceChildren(...rows);
}

// ---------------- model card ----------------
async function loadModelCard() {
  const m = await api("/api/model");
  const t = m.test;
  const [lo, hi] = t.accuracy_ci95;
  $("#model-summary").textContent =
    `Tested on ${t.n} matches from ${m.test_seasons.join(" and ")} that it was never trained on, ` +
    `it called ${pct(t.accuracy)} correctly (95% range ${pct(lo)}–${pct(hi)}). ` +
    (lo <= 0.5 && hi >= 0.5
      ? "That range includes 50%, so on this evidence it cannot be told apart from a coin flip. "
      : `That range ${lo > 0.5 ? "is above" : "is below"} 50%. `) +
    `Its probabilities are slightly better than guessing 50/50 every time ` +
    `(log-loss ${t.log_loss.toFixed(3)} against 0.693 for a coin flip).`;

  const rows = [["Model", t.accuracy, true]].concat(
    Object.entries(BASELINE_LABELS).filter(([k]) => m.baselines[k] != null).map(([k, l]) => [l, m.baselines[k], false]));
  $("#baselines").replaceChildren(...rows.map(([label, v, isModel]) => {
    const row = document.createElement("div");
    row.className = `bar${isModel ? " is-model" : ""}`;
    const name = document.createElement("span");
    name.textContent = label;
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = `${v * 100}%`;
    const half = document.createElement("div");
    half.className = "half";
    half.title = "50%";
    track.append(fill, half);
    const val = document.createElement("span");
    val.className = "val";
    val.textContent = pct(v);
    row.append(name, track, val);
    return row;
  }));
  const ci = document.createElement("p");
  ci.className = "ci";
  const halfWidth = Math.round(((hi - lo) / 2) * 100);
  ci.textContent = `Dashed line is 50%. With ${t.n} matches, any of these could move by about ${halfWidth} points through luck alone.`;
  $("#baselines").append(ci);

  $("#calibration tbody").replaceChildren(...m.calibration.map((c) => {
    const tr = document.createElement("tr");
    for (const text of [`${pct(c.bin_low)}–${pct(c.bin_high)}`, c.n, pct(c.mean_pred), pct(c.actual)]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    }
    return tr;
  }));

  $("#importance").replaceChildren(...m.feature_importance.slice(0, 6).map((f) => {
    const li = document.createElement("li");
    li.textContent = (FEATURE_LABELS[f.feature]?.[0] ?? f.feature);
    if (f.importance <= 0) {
      li.className = "weak";
      li.textContent += " (no measurable help)";
    }
    return li;
  }));

  $("#model-note").textContent =
    `Built from ${m.data_range.matches} IPL matches (${m.data_range.first_date} to ${m.data_range.last_date}). ` +
    `Every input uses only matches played before the one being predicted. ${m.note}`;
}

init().catch((err) => {
  const box = $("#form-error");
  box.hidden = false;
  box.textContent = `Could not load data from the server: ${err.message}`;
});
