const byId = id => document.getElementById(id);
function choose(id, entries) {
  const select = byId(id);
  for (const [value, label] of entries) select.add(new Option(label, value));
}
choose("vacancy", study.jobs.map(j => [j.group, j.role]));
choose("variant", [["document","Vacancy details missing"],["applicant","Applicant fact missing"],["answer","Both records available"]]);
choose("model", Object.entries(study.models));
function render() {
  const row = study.cases.find(r => r.group === byId("vacancy").value && r.mode === byId("variant").value);
  const played = row.models[byId("model").value];
  byId("rule").textContent = row.rule;
  byId("applicant").textContent = row.applicant;
  byId("source").href = row.source;
  const list = byId("actions"); list.replaceChildren();
  for (const turn of played.turns) {
    const li = document.createElement("li"); li.textContent = turn.action;
    if (turn.observation) { const note = document.createElement("small"); note.textContent = turn.observation; li.append(note); }
    list.append(li);
  }
  byId("outcome").textContent = played.outcome;
}
for (const id of ["vacancy","variant","model"]) byId(id).addEventListener("change", render);
for (const [id, rows] of [["results-body", study.results], ["nyc-body", study.nyc]]) {
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const value of row) { const td = document.createElement("td"); td.textContent = value; tr.append(td); }
    byId(id).append(tr);
  }
}
for (const [id, value] of Object.entries(study.notes)) {
  byId(id).textContent = id === "platforms" ? "In the hiring study, " + value : value;
}
const ruleScore = model => study.results.find(([name]) => name === study.models[model])[1];
byId("primary-score").textContent = "ShARC " + ruleScore("base") + " → " + ruleScore("trained") + " of 160 · ";
render();

const workActions = {
  yes: "Remote work allowed",
  no: "Office attendance required",
  employer: "Ask the employer",
  applicant: "Ask the applicant",
};
choose("work-post", study.workplace.map((example, index) => [String(index), example.label]));
function renderWorkplace() {
  const example = study.workplace[Number(byId("work-post").value)];
  const view = example[byId("work-evidence").value];
  byId("work-excerpt").textContent = view.excerpt;
  byId("work-expected").textContent = "Expected action · " + workActions[view.expected];
  byId("work-source").href = view.source;
  const body = byId("work-decisions");
  body.replaceChildren();
  for (const [name, choice] of Object.entries(view.decisions)) {
    const row = body.insertRow();
    row.insertCell().textContent = name;
    row.insertCell().textContent = workActions[choice];
  }
}
byId("work-post").addEventListener("change", renderWorkplace);
byId("work-evidence").addEventListener("change", renderWorkplace);
renderWorkplace();
