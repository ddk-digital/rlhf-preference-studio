// Labelling UI and dashboard. All server text is inserted with textContent (never innerHTML),
// so model responses containing HTML or script cannot execute in the annotator's browser.
(function () {
  const $ = (id) => document.getElementById(id);

  // ---------------- labelling page
  if ($("start")) {
    let annotator = localStorage.getItem("annotator") || "";
    let current = null;
    let shownAt = 0;

    async function next() {
      const r = await fetch("/api/next?annotator=" + encodeURIComponent(annotator));
      const d = await r.json();
      if (d.done) { $("work").classList.add("hidden"); $("done").classList.remove("hidden"); return; }
      current = d;
      $("prompt").textContent = d.prompt;
      $("left").textContent = d.left;
      $("right").textContent = d.right;
      $("rationale").value = "";
      $("status").textContent = "";
      shownAt = performance.now();
    }

    async function submit(choice) {
      if (!current) return;
      const body = {
        item_id: current.item_id, annotator, choice,
        confidence: Number($("confidence").value),
        rationale: $("rationale").value,
        duration_ms: Math.round(performance.now() - shownAt),
      };
      current = null;
      const r = await fetch("/api/label", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) { $("status").textContent = (await r.json()).error; return; }
      next();
    }

    function begin() {
      annotator = $("name").value.trim() || annotator;
      if (!annotator) return;
      localStorage.setItem("annotator", annotator);
      $("who").textContent = annotator;
      $("login").classList.add("hidden");
      $("work").classList.remove("hidden");
      next();
    }

    $("name").value = annotator;
    $("start").addEventListener("click", begin);
    $("name").addEventListener("keydown", (e) => { if (e.key === "Enter") begin(); });
    document.querySelectorAll("button[data-choice]").forEach((b) => b.addEventListener("click", () => submit(b.dataset.choice)));
    document.addEventListener("keydown", (e) => {
      if (document.activeElement && ["TEXTAREA", "INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
      const map = { "1": "left", "2": "right", "3": "tie" };
      if (map[e.key]) submit(map[e.key]);
    });
  }

  // ---------------- dashboard page
  if ($("board")) {
    function cell(row, text) { const td = document.createElement("td"); td.textContent = text; row.appendChild(td); }
    fetch("/api/stats").then((r) => r.json()).then((s) => {
      $("summary").textContent = `${s.items} items (${s.gold_items} gold) · ${s.labels} labels · Fleiss' kappa ${s.fleiss_kappa ?? "n/a"} · ${s.exportable_pairs} pairs ready for DPO export`;
      const max = Math.max(...s.leaderboard.map((r) => r.elo), 1000);
      s.leaderboard.forEach((r, i) => {
        const tr = document.createElement("tr");
        cell(tr, i + 1); cell(tr, r.model); cell(tr, r.elo); cell(tr, `${r.ci95[0]} – ${r.ci95[1]}`); cell(tr, r.comparisons);
        const td = document.createElement("td"); const bar = document.createElement("div");
        bar.className = "bar"; bar.style.width = Math.max(4, 100 * (r.elo - 700) / (max - 700)) + "%"; td.appendChild(bar); tr.appendChild(td);
        $("board").appendChild(tr);
      });
      s.annotators.forEach((a) => {
        const tr = document.createElement("tr");
        cell(tr, a.name); cell(tr, a.labels);
        cell(tr, a.gold_accuracy == null ? "–" : Math.round(100 * a.gold_accuracy) + "%");
        cell(tr, Math.round(100 * a.left_rate) + "%");
        cell(tr, a.agreement == null ? "–" : Math.round(100 * a.agreement) + "%");
        cell(tr, a.flags.join(", ") || "ok");
        if (a.flags.length) tr.className = "flag";
        $("annotators").appendChild(tr);
      });
    });
  }
})();
