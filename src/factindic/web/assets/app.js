(() => {
  const els = {
    form: document.getElementById("summarizeForm"),
    sourceText: document.getElementById("sourceText"),
    charWordCount: document.getElementById("charWordCount"),
    docIdMeta: document.getElementById("docIdMeta"),
    sampleBar: document.getElementById("sampleBar"),
    modeSelect: document.getElementById("modeSelect"),
    inputLangSelect: document.getElementById("inputLangSelect"),
    outputLangSelect: document.getElementById("outputLangSelect"),
    lengthSelect: document.getElementById("lengthSelect"),
    factBudgetInput: document.getElementById("factBudgetInput"),
    maxRevInput: document.getElementById("maxRevInput"),
    useNliCheck: document.getElementById("useNliCheck"),
    useLlmSumCheck: document.getElementById("useLlmSumCheck"),
    saveArtifactsCheck: document.getElementById("saveArtifactsCheck"),
    runBtn: document.getElementById("runBtn"),
    runBtnLabel: document.getElementById("runBtnLabel"),
    clearBtn: document.getElementById("clearBtn"),
    unloadBtn: document.getElementById("unloadBtn"),
    healthDot: document.getElementById("healthDot"),
    healthText: document.getElementById("healthText"),
    errorBanner: document.getElementById("errorBanner"),
    errorTitle: document.getElementById("errorTitle"),
    errorMessage: document.getElementById("errorMessage"),
    emptyState: document.getElementById("emptyState"),
    loadingState: document.getElementById("loadingState"),
    resultsContainer: document.getElementById("resultsContainer"),
    summaryBadges: document.getElementById("summaryBadges"),
    summaryMetrics: document.getElementById("summaryMetrics"),
    finalSummaryText: document.getElementById("finalSummaryText"),
    draftCompareBox: document.getElementById("draftCompareBox"),
    draftGenName: document.getElementById("draftGenName"),
    draftSummaryText: document.getElementById("draftSummaryText"),
    revisedCompareText: document.getElementById("revisedCompareText"),
    countClaims: document.getElementById("countClaims"),
    countFacts: document.getElementById("countFacts"),
    tabClaims: document.getElementById("tab-claims"),
    tabFacts: document.getElementById("tab-facts"),
    tabCoverage: document.getElementById("tab-coverage"),
    activeSpanLabel: document.getElementById("activeSpanLabel"),
    clearHighlightBtn: document.getElementById("clearHighlightBtn"),
    sourceHighlightedText: document.getElementById("sourceHighlightedText"),
    artifactPathText: document.getElementById("artifactPathText"),
    copyJsonBtn: document.getElementById("copyJsonBtn"),
    rawJsonPre: document.getElementById("rawJsonPre"),
  };

  let activeDocumentId = null;
  let lastPayload = null;
  let focusedSpanRange = null;

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function statusTone(status) {
    const s = String(status || "").toLowerCase();
    if (s === "supported" || s === "valid" || s === "complete" || s === "ok" || s === "clean") return "badge-green";
    if (s === "partially_supported" || s === "partial" || s === "revised" || s === "flagged" || s === "fallback") return "badge-yellow";
    if (s === "contradicted" || s === "invalid" || s === "failed" || s === "exhausted") return "badge-red";
    if (s === "unsupported" || s === "over_compressed") return "badge-orange";
    return "badge-blue";
  }

  function updateCounts() {
    const txt = els.sourceText.value || "";
    const words = txt.trim() ? txt.trim().split(/\s+/).length : 0;
    els.charWordCount.textContent = `${txt.length} chars · ${words} words`;
  }

  async function refreshHealth() {
    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) throw new Error("Health endpoint failed");
      const h = await resp.json();
      els.healthDot.className = `status-dot ${h.model_loaded ? "loaded" : "online"}`;
      const dev = h.cuda_available ? `GPU ${h.vram_allocated_mb}/${h.vram_total_mb} MB` : "CPU";
      const mod = h.model_loaded ? `${h.model_id} (${h.resolved_revision || "loaded"})` : "Model idle";
      els.healthText.textContent = `${dev} · ${mod}`;
      els.unloadBtn.disabled = !h.model_loaded && !h.nli_loaded;
    } catch {
      els.healthDot.className = "status-dot";
      els.healthText.textContent = "Backend unreachable";
    }
  }

  async function loadExamples() {
    try {
      const resp = await fetch("/api/examples");
      if (!resp.ok) return;
      const items = await resp.json();
      els.sampleBar.innerHTML = `<span class="sample-label">Samples:</span>`;
      items.forEach((item) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-pill";
        btn.textContent = item.label;
        btn.addEventListener("click", () => {
          els.sourceText.value = item.source_text;
          activeDocumentId = item.document_id;
          els.docIdMeta.textContent = `doc: ${item.document_id}`;
          const hintMap = {
            hi: "hi",
            en: "en",
            devanagari_hinglish: "hi_en_deva",
            roman_hinglish: "hi_en_roman",
          };
          if (hintMap[item.category]) {
            els.inputLangSelect.value = hintMap[item.category];
          }
          updateCounts();
        });
        els.sampleBar.appendChild(btn);
      });
    } catch {
      // Ignore quietly if offline without dataset
    }
  }

  function setTab(tabName) {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b.dataset.tab === tabName;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      const active = p.id === `tab-${tabName}`;
      p.classList.toggle("active", active);
      p.hidden = !active;
    });
  }

  function focusSourceSpan(start, end, label) {
    focusedSpanRange = { start, end };
    renderSourceViewer(lastPayload);
    setTab("source");
    els.activeSpanLabel.textContent = `${label} · [${start}:${end})`;
    const hit = els.sourceHighlightedText.querySelector("mark.span-hit.focused");
    if (hit) hit.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function renderSummaryHeader(payload) {
    const r = payload.result;
    const rev = r.revision_outcome;
    const verCounts = rev.final_verification.status_counts || {};
    const cov = r.final_coverage;
    const compStatus = r.normalized_inventory.completeness_status || "uncertain";

    els.summaryBadges.innerHTML = [
      `<span class="badge badge-blue">${esc(r.language)} · ${esc((r.scripts || []).join("+"))}</span>`,
      `<span class="badge ${statusTone(compStatus)}">inventory: ${esc(compStatus)}</span>`,
      ...Object.entries(verCounts).map(
        ([k, v]) => `<span class="badge ${statusTone(k)}">${esc(k)}: ${v}</span>`
      ),
    ].join("");

    const ratio = payload.source_text.length
      ? `${Math.round((rev.final_text.length / payload.source_text.length) * 100)}% len`
      : "—";
    els.summaryMetrics.innerHTML = [
      `<span>run: ${esc(r.run_id)}</span>`,
      `<span>critical_cov: ${(cov.critical_fact_coverage * 100).toFixed(0)}%</span>`,
      `<span>selected_cov: ${(cov.selected_fact_coverage * 100).toFixed(0)}%</span>`,
      `<span>revisions: ${rev.revision_count}</span>`,
      `<span>compression: ${ratio}</span>`,
      `<span>latency: ${r.latency_ms} ms</span>`,
    ].join("");

    els.finalSummaryText.textContent = rev.final_text || "No verified claims retained after conservative revision.";

    if (rev.revision_count > 0 || r.draft_summary.text !== rev.final_text) {
      els.draftCompareBox.hidden = false;
      els.draftGenName.textContent = r.draft_summary.generator_name;
      els.draftSummaryText.textContent = r.draft_summary.text || "—";
      els.revisedCompareText.textContent = rev.final_text || "—";
    } else {
      els.draftCompareBox.hidden = true;
    }
  }

  function renderClaimsTab(payload) {
    const claims = payload.result.revision_outcome.final_verification.claim_results || [];
    els.countClaims.textContent = String(claims.length);
    if (!claims.length) {
      els.tabClaims.innerHTML = `<div class="record-row"><p class="record-title">No claims were present in the final summary.</p></div>`;
      return;
    }
    const factMap = new Map(
      (payload.result.normalized_inventory.facts || []).map((f) => [f.fact_id, f])
    );

    els.tabClaims.innerHTML = claims
      .map((c) => {
        const checkBool = (name, val) => {
          if (val === null || val === undefined) return "";
          const cls = val ? "badge-green" : "badge-red";
          return `<span class="badge ${cls}">${esc(name)}: ${val ? "ok" : "fail"}</span>`;
        };
        const checkStr = (name, val) => {
          if (!val || val === "not_applicable") return "";
          const cls = val === "ok" || val === "consistent" ? "badge-green" : val === "ambiguous" ? "badge-yellow" : "badge-red";
          return `<span class="badge ${cls}">${esc(name)}: ${esc(val)}</span>`;
        };

        const links = (c.trace_links || [])
          .flatMap((tl) =>
            (tl.spans || []).map((sp, i) => ({
              fid: tl.fact_id,
              start: sp[0],
              end: sp[1],
              quote: (tl.evidence_quotes || [])[i] || "",
            }))
          )
          .filter((x) => x.end > x.start);

        const fallbackLink =
          !links.length && (c.matched_fact_ids || []).length
            ? (factMap.get(c.matched_fact_ids[0])?.evidence_spans || []).map((sp) => ({
                fid: c.matched_fact_ids[0],
                start: sp.start_char,
                end: sp.end_char,
                quote: sp.text,
              }))
            : [];

        const allLinks = links.length ? links : fallbackLink;
        const linkButtons = allLinks
          .map(
            (lk) =>
              `<button type="button" class="quote-link" data-start="${lk.start}" data-end="${lk.end}" data-label="${esc(c.claim_id)} → ${esc(lk.fid)}">` +
              `[${lk.start}:${lk.end}] "${esc(lk.quote.slice(0, 140))}${lk.quote.length > 140 ? "..." : ""}"` +
              `</button>`
          )
          .join("");

        const reasonsHtml = (c.reasons || []).length
          ? `<ul class="reason-list">${c.reasons.map((rs) => `<li>${esc(rs)}</li>`).join("")}</ul>`
          : "";

        return `
          <div class="record-row">
            <div class="record-top">
              <p class="record-title">${esc(c.claim_text)}</p>
              <span class="badge ${statusTone(c.status)}">${esc(c.status)}</span>
            </div>
            <div class="checks-grid">
              <span class="badge mono">${esc(c.claim_id)}</span>
              ${checkBool("entity", c.entity_consistent)}
              ${checkBool("spo", c.spo_consistent)}
              ${checkBool("polarity", c.polarity_consistent)}
              ${checkBool("modality", c.modality_consistent)}
              ${checkBool("attr", c.attribution_consistent)}
              ${checkBool("unit", c.unit_consistent)}
              ${checkBool("causal", c.causal_consistent)}
              ${checkStr("numeric", c.numeric_status)}
              ${checkStr("temporal", c.temporal_status)}
            </div>
            ${linkButtons}
            ${reasonsHtml}
          </div>
        `;
      })
      .join("");

    els.tabClaims.querySelectorAll(".quote-link").forEach((btn) => {
      btn.addEventListener("click", () => {
        focusSourceSpan(Number(btn.dataset.start), Number(btn.dataset.end), btn.dataset.label);
      });
    });
  }

  function renderFactsTab(payload) {
    const norm = payload.result.normalized_inventory;
    const plan = payload.result.coverage_plan;
    const rankMap = new Map(
      [...(plan.selected_facts || []), ...(plan.unselected_facts || [])].map((rf) => [rf.fact.fact_id, rf])
    );
    const facts = norm.facts || [];
    els.countFacts.textContent = String(facts.length);

    const conflictBanner = (norm.conflict_pairs || []).length
      ? `<div class="error-banner" style="background: var(--tint-yellow); border-color: var(--gb-yellow);">
           <strong style="color: var(--gb-yellow);">Source Conflicts Preserved</strong>
           <p>${esc(norm.conflict_pairs.map((p) => `${p[0]} vs ${p[1]}`).join(" · "))}</p>
         </div>`
      : "";

    if (!facts.length) {
      els.tabFacts.innerHTML = conflictBanner + `<div class="record-row"><p class="record-title">No validated propositions extracted in Stage B.</p></div>`;
      return;
    }

    const cards = facts
      .map((f) => {
        const rf = rankMap.get(f.fact_id);
        const tier = rf ? rf.priority_tier : "optional";
        const selectedBadge = rf?.selected ? `<span class="badge badge-green">selected</span>` : `<span class="badge">omitted</span>`;
        const spansHtml = (f.evidence_spans || [])
          .map(
            (sp) =>
              `<button type="button" class="quote-link" data-start="${sp.start_char}" data-end="${sp.end_char}" data-label="${esc(f.fact_id)}">` +
              `[${sp.start_char}:${sp.end_char}] (${esc(sp.match_type)}) "${esc(sp.text)}"` +
              `</button>`
          )
          .join("");

        const qty = (f.quantities || []).map((q) => q.surface_form).join(", ") || "—";
        const tmp = (f.temporal || []).map((t) => t.surface_form).join(", ") || "—";

        return `
          <div class="record-row">
            <div class="record-top">
              <p class="record-title">${esc(f.normalized_representation || (f.original_surface_forms || [])[0] || f.fact_id)}</p>
              <div class="badge-group">
                <span class="badge ${statusTone(f.validation_status)}">${esc(f.validation_status)}</span>
                <span class="badge ${tier === "critical" ? "badge-orange" : "badge-blue"}">${esc(tier)}</span>
                ${selectedBadge}
              </div>
            </div>
            <div class="spo-grid">
              <div class="spo-cell"><label>Subject</label>${esc(f.subject || "—")}</div>
              <div class="spo-cell"><label>Predicate</label>${esc(f.predicate || "—")}</div>
              <div class="spo-cell"><label>Object</label>${esc(f.object || "—")}</div>
              <div class="spo-cell"><label>Polarity / Modality</label>${esc(f.polarity)} · ${esc(f.modality)}</div>
              <div class="spo-cell"><label>Attribution</label>${esc(f.attribution || "—")}</div>
              <div class="spo-cell"><label>Qty / Temporal</label>${esc(qty)} · ${esc(tmp)}</div>
            </div>
            ${spansHtml}
          </div>
        `;
      })
      .join("");

    els.tabFacts.innerHTML = conflictBanner + cards;
    els.tabFacts.querySelectorAll(".quote-link").forEach((btn) => {
      btn.addEventListener("click", () => {
        focusSourceSpan(Number(btn.dataset.start), Number(btn.dataset.end), btn.dataset.label);
      });
    });
  }

  function renderSourceViewer(payload) {
    if (!payload) return;
    const text = payload.source_text;
    const spans = [];

    if (focusedSpanRange) {
      spans.push({ start: focusedSpanRange.start, end: focusedSpanRange.end, id: "focused", focused: true });
    } else {
      (payload.result.normalized_inventory.facts || []).forEach((f) => {
        (f.evidence_spans || []).forEach((sp) => {
          if (sp.start_char >= 0 && sp.end_char <= text.length && sp.end_char > sp.start_char) {
            spans.push({ start: sp.start_char, end: sp.end_char, id: f.fact_id, focused: false });
          }
        });
      });
    }

    spans.sort((a, b) => a.start - b.start || b.end - a.end);
    // Merge overlapping intervals non-destructively for clean single-pass HTML rendering
    const merged = [];
    for (const sp of spans) {
      if (!merged.length || sp.start >= merged[merged.length - 1].end) {
        merged.push({ ...sp });
      }
    }

    let cursor = 0;
    let html = "";
    for (const sp of merged) {
      if (sp.start > cursor) html += esc(text.slice(cursor, sp.start));
      const cls = sp.focused ? "span-hit focused" : "span-hit";
      html += `<mark class="${cls}" title="${esc(sp.id)} [${sp.start}:${sp.end}]">${esc(text.slice(sp.start, sp.end))}</mark>`;
      cursor = sp.end;
    }
    if (cursor < text.length) html += esc(text.slice(cursor));
    els.sourceHighlightedText.innerHTML = html;
  }

  function renderCoverageTab(payload) {
    const r = payload.result;
    const cov = r.final_coverage;
    const draft = r.draft_summary;
    const rev = r.revision_outcome;

    const stats = [
      ["Critical Fact Coverage", `${(cov.critical_fact_coverage * 100).toFixed(1)}%`],
      ["Selected Fact Coverage", `${(cov.selected_fact_coverage * 100).toFixed(1)}%`],
      ["Quantitative Fidelity", `${(cov.quantitative_preservation_rate * 100).toFixed(1)}%`],
      ["Attribution Fidelity", `${(cov.attribution_preservation_rate * 100).toFixed(1)}%`],
      ["Source Completeness Ratio", `${(cov.source_completeness_ratio * 100).toFixed(1)}%`],
      ["Over-Compression Risk", cov.potential_over_compression ? "Yes" : "No"],
    ]
      .map(([k, v]) => `<div class="cov-stat"><span class="k">${esc(k)}</span><span class="v">${esc(v)}</span></div>`)
      .join("");

    const omissions = (cov.important_omissions || []).length
      ? `<div class="record-row">
           <strong>Important Omissions</strong>
           <ul class="reason-list">${cov.important_omissions.map((o) => `<li>${esc(o)}</li>`).join("")}</ul>
         </div>`
      : `<div class="record-row"><p class="record-title">No critical or selected fact omissions detected.</p></div>`;

    const exprHtml = `
      <div class="record-row">
        <strong>Stage E Fact Realization</strong>
        <div class="spo-grid">
          <div class="spo-cell"><label>Selected Passed</label>${esc((draft.used_fact_ids || []).join(", ") || "—")}</div>
          <div class="spo-cell"><label>Verified Expressed</label>${esc((draft.expressed_fact_ids || []).join(", ") || "—")}</div>
          <div class="spo-cell"><label>Omitted in Draft</label>${esc((draft.omitted_fact_ids || []).join(", ") || "—")}</div>
        </div>
      </div>
    `;

    const stagesRows = Object.entries(r.stage_statuses || {})
      .map(
        ([st, val]) =>
          `<tr><td class="mono">${esc(st)}</td><td><span class="badge ${statusTone(val)}">${esc(val)}</span></td></tr>`
      )
      .join("");

    const stepsHtml = (rev.steps || []).length
      ? `<div class="record-row">
           <strong>Stage H Revision Trace</strong>
           ${rev.steps
             .map(
               (st) =>
                 `<div class="spo-cell"><label>Attempt ${st.attempt} · ${esc(JSON.stringify(st.reverified_status_counts))}</label>` +
                 `<div>${esc((st.actions || []).join(" · "))}</div></div>`
             )
             .join("")}
         </div>`
      : "";

    els.tabCoverage.innerHTML = `
      <div class="cov-grid">${stats}</div>
      ${omissions}
      ${exprHtml}
      ${stepsHtml}
      <table class="stage-table">
        <thead><tr><th>Pipeline Stage</th><th>Status</th></tr></thead>
        <tbody>${stagesRows}</tbody>
      </table>
    `;
  }

  function renderJsonTab(payload) {
    const art = payload.telemetry?.artifact_dir;
    els.artifactPathText.textContent = art
      ? `Saved run bundle: ${art}`
      : "Artifacts not persisted (enable Save Artifacts to export bundle)";
    els.rawJsonPre.textContent = JSON.stringify(payload.result, null, 2);
  }

  function showError(title, msg) {
    els.errorTitle.textContent = title;
    els.errorMessage.textContent = msg;
    els.errorBanner.hidden = false;
  }

  function hideError() {
    els.errorBanner.hidden = true;
  }

  async function runSummarize(e) {
    e.preventDefault();
    const text = els.sourceText.value.trim();
    if (!text) {
      showError("Input Required", "Paste a source passage or choose a sample before running.");
      return;
    }

    hideError();
    focusedSpanRange = null;
    els.emptyState.hidden = true;
    els.resultsContainer.hidden = true;
    els.loadingState.hidden = false;
    els.runBtn.disabled = true;
    els.runBtnLabel.textContent = "Running Pipeline A–H...";

    const body = {
      source_text: text,
      document_id: activeDocumentId,
      input_language: els.inputLangSelect.value,
      output_language: els.outputLangSelect.value,
      mode: els.modeSelect.value,
      summary_length: els.lengthSelect.value,
      fact_budget: Number(els.factBudgetInput.value || 4),
      max_revisions: Number(els.maxRevInput.value || 2),
      use_nli: els.useNliCheck.checked,
      use_llm_summary: els.useLlmSumCheck.checked,
      save_artifacts: els.saveArtifactsCheck.checked,
    };

    try {
      const resp = await fetch("/api/summarize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `Server returned HTTP ${resp.status}`);
      }
      lastPayload = data;
      renderSummaryHeader(data);
      renderClaimsTab(data);
      renderFactsTab(data);
      renderSourceViewer(data);
      renderCoverageTab(data);
      renderJsonTab(data);

      els.loadingState.hidden = true;
      els.resultsContainer.hidden = false;
      refreshHealth();
    } catch (err) {
      els.loadingState.hidden = true;
      els.emptyState.hidden = !lastPayload;
      if (lastPayload) els.resultsContainer.hidden = false;
      showError("Execution Failed", err.message || String(err));
    } finally {
      els.runBtn.disabled = false;
      els.runBtnLabel.textContent = "Generate & Verify Summary";
    }
  }

  // Event listeners
  els.form.addEventListener("submit", runSummarize);
  els.sourceText.addEventListener("input", () => {
    activeDocumentId = null;
    els.docIdMeta.textContent = "";
    updateCounts();
  });
  els.sourceText.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      els.form.requestSubmit();
    }
  });
  els.clearBtn.addEventListener("click", () => {
    els.sourceText.value = "";
    activeDocumentId = null;
    els.docIdMeta.textContent = "";
    updateCounts();
    hideError();
  });
  els.unloadBtn.addEventListener("click", async () => {
    els.unloadBtn.disabled = true;
    await fetch("/api/unload", { method: "POST" });
    refreshHealth();
  });
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setTab(btn.dataset.tab));
  });
  els.clearHighlightBtn.addEventListener("click", () => {
    focusedSpanRange = null;
    els.activeSpanLabel.textContent = "Showing all aligned evidence spans";
    renderSourceViewer(lastPayload);
  });
  els.copyJsonBtn.addEventListener("click", async () => {
    if (!lastPayload) return;
    await navigator.clipboard.writeText(JSON.stringify(lastPayload.result, null, 2));
    els.copyJsonBtn.textContent = "Copied";
    setTimeout(() => {
      els.copyJsonBtn.textContent = "Copy JSON";
    }, 1500);
  });

  updateCounts();
  refreshHealth();
  loadExamples();
})();
