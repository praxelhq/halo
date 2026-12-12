// Static comparison of four views of each fictional policy. No inference runs in the browser.
(() => {
  const views = {complete: "Full record", person: "Missing detail", desk: "Missing rule", decisive: "Decisive fact"};
  const actions = {yes: "Yes", no: "No", person: "Ask user", desk: "Check rule"};
  const el = id => document.getElementById(id);
  const data = window.DECISIONS;
  const unavailable = () => {
    el("policy-status").textContent = "Policy comparisons are unavailable. The hiring study and its recorded decisions follow below.";
  };
  if (!Array.isArray(data?.cases) || !data.cases.length || !data.models) return unavailable();

  const groups = new Map();
  for (const row of data.cases) {
    if (!row?.group || !row.domain || !Object.hasOwn(views, row.view) || !row.state || !row.question ||
        !Object.hasOwn(actions, row.gold) || !row.criteria?.[row.gold]) {
      return unavailable();
    }
    if (!groups.has(row.group)) groups.set(row.group, {});
    const group = groups.get(row.group);
    if (group[row.view]) return unavailable();
    group[row.view] = row;
  }
  const scenarios = [...groups.values()];
  const viewKeys = Object.keys(views);
  if (scenarios.some(group => viewKeys.some(view => !group[view]))) return unavailable();
  const choice = (row, key) => row.predictions?.[key];
  const models = Object.entries(data.models).filter(([key]) =>
    data.cases.some(row => Object.hasOwn(actions, choice(row, key)))
  );
  if (!models.length) return unavailable();

  function modelRow(body, name) {
    const row = body.insertRow();
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = name;
    row.append(heading);
    return row;
  }

  const requests = row => row.gold === "person" || row.gold === "desk";
  const needsFacts = data.cases.filter(requests);
  const canAnswer = data.cases.filter(row => !requests(row));
  const missing = data.cases.some(row => models.some(([key]) => !Object.hasOwn(actions, choice(row, key))));
  el("missing-key").hidden = !missing;
  for (const [key, name] of models) {
    const correct = row => choice(row, key) === row.gold;
    const row = modelRow(el("policy-summary"), name);
    const right = data.cases.filter(correct).length;
    const paired = scenarios.filter(group => viewKeys.every(view => correct(group[view]))).length;
    const guessed = needsFacts.filter(item => ["yes", "no"].includes(choice(item, key))).length;
    const extra = canAnswer.filter(item => ["person", "desk"].includes(choice(item, key))).length;
    for (const [count, total] of [[right, data.cases.length], [paired, scenarios.length], [guessed, needsFacts.length], [extra, canAnswer.length]]) {
      row.insertCell().textContent = count + " / " + total;
    }
  }
  el("score-note").textContent = "Each of the " + scenarios.length + " scenarios has four related versions. We count a scenario as fully correct only if the model chooses the right action in all four." +
    (missing ? " Missing responses count as incorrect, never as guesses or requests." : "");
  const domains = new Set(data.cases.map(row => row.domain));
  el("policy-caption").textContent = data.cases.length + " fictional cases across " + domains.size + " domains. This replay uses saved model outputs.";
  if (data.note) {
    el("policy-note-extra").textContent = data.note;
    el("policy-note-extra").hidden = false;
  }
  if (Number.isInteger(data.hosted_calls) && data.hosted_calls > 0) {
    el("policy-platforms").textContent = "The fictional policy tests used a further " +
      data.hosted_calls.toLocaleString("en-US") + " calls through OpenRouter.";
    el("policy-platforms").hidden = false;
  }

  // Isolate changed text on each line, preserving the exact record including punctuation.
  function highlight(record, full) {
    const parts = full.split("\n");
    el("policy-evidence").replaceChildren();
    record.split("\n").forEach((line, i) => {
      if (i) el("policy-evidence").append("\n");
      const original = (parts[i] || "").split(" ");
      const edited = line.split(" ");
      let left = 0, right = 0;
      while (left < edited.length && edited[left] === original[left]) left++;
      while (right < Math.min(original.length, edited.length) - left &&
        edited.at(-1 - right) === original.at(-1 - right)) right++;
      const mark = document.createElement("mark");
      mark.textContent = edited.slice(left, edited.length - right).join(" ");
      const before = edited.slice(0, left).join(" ");
      const after = edited.slice(edited.length - right).join(" ");
      el("policy-evidence").append(before);
      if (mark.textContent) {
        if (before) el("policy-evidence").append(" ");
        el("policy-evidence").append(mark);
      }
      if (after) el("policy-evidence").append(" ", after);
    });
  }

  const select = el("policy-case");
  for (const [i, group] of scenarios.entries()) {
    const domain = group.complete.domain.replace(/[-_]/g, " ");
    const prefix = String(i + 1).padStart(2, "0");
    select.add(new Option(prefix + " · " + domain[0].toUpperCase() + domain.slice(1), String(i)));
  }
  const headings = new Map();
  for (const [view, name] of Object.entries(views)) {
    el("policy-view").add(new Option(name, view));
    const header = document.createElement("th");
    header.scope = "col";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.setAttribute("aria-controls", "policy-evidence expected");
    button.addEventListener("click", () => render(view));
    header.append(button);
    headings.set(view, button);
    el("matrix-head").append(header);
  }

  let selected = "person";
  function render(view) {
    selected = view;
    el("policy-view").value = view;
    const group = scenarios[select.selectedIndex];
    const record = group[view];
    for (const [id, button] of headings) button.setAttribute("aria-pressed", String(id === view));
    el("view-name").textContent = "Evidence · " + views[view];
    el("policy-question").textContent = record.question.split("?")[0] + "?";
    highlight(record.state, group.complete.state);
    el("change-key").hidden = !el("policy-evidence").querySelector("mark");
    el("expected").textContent = record.criteria[record.gold];
    el("full-question").textContent = record.question;
    el("policy-id").textContent = record.id;
    el("policy-options").replaceChildren();
    for (const [key, description] of Object.entries(record.criteria)) {
      const title = document.createElement("dt");
      const detail = document.createElement("dd");
      title.textContent = actions[key];
      detail.textContent = description;
      el("policy-options").append(title, detail);
    }

    el("snapshot").replaceChildren();
    const body = el("matrix-body");
    body.replaceChildren();
    const reference = modelRow(body, "Expected");
    for (const id of viewKeys) {
      const cell = reference.insertCell();
      cell.textContent = actions[group[id].gold];
      cell.classList.toggle("current", id === view);
    }
    for (const [key, name] of models) {
      const row = modelRow(body, name);
      for (const id of viewKeys) {
        const cell = row.insertCell();
        const prediction = choice(group[id], key);
        cell.classList.toggle("current", id === view);
        if (!Object.hasOwn(actions, prediction)) {
          cell.textContent = "—";
          cell.setAttribute("aria-label", "No response");
          continue;
        }
        const match = prediction === group[id].gold;
        const value = document.createElement("span");
        value.className = match ? "right" : "wrong";
        value.textContent = actions[prediction];
        cell.append(value);
        cell.setAttribute("aria-label", value.textContent + (match ? ", correct" : ", incorrect"));
        if (id === view && (key === "scale" || key === "decide")) {
          const item = document.createElement("div");
          const label = document.createElement("span");
          label.textContent = name;
          item.append(label, value.cloneNode(true));
          el("snapshot").append(item);
        }
      }
    }
    el("policy-update").textContent = select.selectedOptions[0].text + ". " + views[view] +
      ". " + record.state + " Expected action. " + record.criteria[record.gold];
  }

  select.addEventListener("change", () => render(selected));
  for (const link of document.querySelectorAll("[data-scenario]")) {
    link.addEventListener("click", () => {
      select.selectedIndex = Number(link.dataset.scenario);
      render(link.dataset.view);
      select.focus({preventScroll: true});
    });
  }
  el("policy-view").addEventListener("change", event => render(event.target.value));
  for (const [id, step] of [["prev", -1], ["next", 1]]) {
    el(id).addEventListener("click", () => {
      select.selectedIndex = (select.selectedIndex + step + scenarios.length) % scenarios.length;
      render(selected);
    });
  }
  const disagreements = scenarios.flatMap(group => viewKeys.map(view => group[view])).flatMap((record, i) => {
    const answers = models.map(([key]) => choice(record, key)).filter(answer => Object.hasOwn(actions, answer));
    return new Set(answers).size > 1 ? [i] : [];
  });
  if (disagreements.length > 0) {
    el("disagree").hidden = false;
    el("disagree").addEventListener("click", () => {
      const current = select.selectedIndex * viewKeys.length + viewKeys.indexOf(selected);
      const next = disagreements.find(i => i > current) ?? disagreements[0];
      select.selectedIndex = Math.floor(next / viewKeys.length);
      render(viewKeys[next % viewKeys.length]);
      if (el("policy-controls").getBoundingClientRect().top < 0) el("policy-controls").scrollIntoView();
    });
  }
  render(selected);
  el("policy-status").hidden = true;
  el("policy-body").hidden = false;
  el("policy-controls").hidden = false;
})();
