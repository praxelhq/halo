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
for (const [id, value] of Object.entries(study.notes)) byId(id).textContent = value;
render();
