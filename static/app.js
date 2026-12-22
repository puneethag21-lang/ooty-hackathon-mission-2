(() => {
  "use strict";

  const CLUSTER_COLORS = [
    "#38bdf8",
    "#f59e0b",
    "#22c55e",
    "#eab308",
    "#fb7185",
    "#2dd4bf",
    "#f97316",
    "#94a3b8",
  ];

  const HABITAT_LABELS = {
    shola_forest: "Shola Forest",
    montane_forest: "Montane Forest",
    grassland_edge: "Grassland",
    wetland_stream: "Wetland",
    urban_edge: "Urban Edge",
    dry_alpine_peak: "Dry Alpine Peak",
  };

  const CHARTS = {
    umap: {
      src: "/static/charts/umap_discovery_map.png",
      alt: "UMAP discovery map from Colab validation",
      caption: (ev) => `Silhouette: ${ev.silhouette_score ?? "0.945"} · Avg Purity: ${ev.avg_cluster_purity ?? "1.0"} · Pool Audio Caught: ${ev.pool_unknown_audio_caught ?? "26/30"} · Pool Image Caught: ${ev.pool_unknown_image_caught ?? "16/16"}`,
    },
    calibration: {
      src: "/static/charts/calibration_plots.png",
      alt: "Open-set calibration plots from Colab validation",
      caption: (ev) => `Audio Known Acc: ${fmtPct(ev.audio_open_set_known_acc)} · Audio Unknown Recall: ${fmtPct(ev.audio_open_set_unknown_recall)} · Vision Known Acc: ${fmtPct(ev.vision_open_set_known_acc)} · Vision Unknown Recall: ${fmtPct(ev.vision_open_set_unknown_recall)}`,
    },
    noise: {
      src: "/static/charts/noise_confusion_matrix.png",
      alt: "Noise gate confusion matrix from Colab validation",
      caption: (ev) => `5-Fold CV Accuracy: ${fmtPct(ev.noise_gate_cv_accuracy)} · ROC-AUC: ${ev.noise_gate_roc_auc ?? "0.9349"} · Pool Noise Rejected: ${ev.pool_noise_rejected ?? "10/10"}`,
    },
  };

  const state = {
    activeTab: "identify",
    liveMode: "camera",
    health: null,
    dashboard: null,
    clusters: [],
    config: null,
    umapMod: "all",
    highlightedCluster: null,
    hitPoints: [],
    chartTab: "umap",
    bucketFilter: "all",
    logSearch: "",
    chatPrevId: null,
    chatBusy: false,
    // Live Camera & Mic state
    cameraStream: null,
    autoScanTimer: null,
    isAnalyzing: false,
    micStream: null,
    micAudioCtx: null,
    micProcessor: null,
    micSource: null,
    micSilentGain: null,
    micAnalyser: null,
    micChunks: [],
    micSampleRate: 48000,
    micRecording: false,
    micCountdownTimer: null,
    micRafId: null,
    micEndsAt: 0,
  };

  const ANALYZE_TIMEOUT_MS = 6000;
  const MIC_DURATION_MS = 5000;
  const TARGET_WAV_SR = 16000;

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function titleCase(str) {
    if (!str) return "";
    return String(str)
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "";
    return `${Math.round(Number(v) * 100)}%`;
  }

  function fmtNum(v, digits = 3) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function clusterColor(cid) {
    if (cid === null || cid === undefined || cid < 0) return "#64748b";
    return CLUSTER_COLORS[cid % CLUSTER_COLORS.length];
  }

  function formatInline(raw) {
    let s = esc(raw);
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    return s;
  }

  function renderMarkdown(text) {
    if (!text || !text.trim()) return "";
    const lines = text.trim().split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const out = [];
    let listBuf = [];
    const flush = () => {
      if (listBuf.length) {
        out.push("<ul>" + listBuf.map((item) => `<li>${formatInline(item)}</li>`).join("") + "</ul>");
        listBuf = [];
      }
    };
    lines.forEach((line) => {
      if (/^[-*•]\s+/.test(line)) {
        listBuf.push(line.replace(/^[-*•]\s+/, ""));
      } else {
        flush();
        out.push(`<p>${formatInline(line)}</p>`);
      }
    });
    flush();
    return out.join("");
  }

  function toast(msg, kind = "ok") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    $("toast-stack").appendChild(el);
    window.setTimeout(() => el.remove(), 4000);
  }

  async function apiFetch(url, options = {}, timeoutMs = 0) {
    let controller = null;
    let timer = null;
    const fetchOpts = { ...options };
    if (timeoutMs > 0) {
      controller = new AbortController();
      fetchOpts.signal = controller.signal;
      timer = window.setTimeout(() => controller.abort(), timeoutMs);
    }
    try {
      const res = await fetch(url, fetchOpts);
      const ct = res.headers.get("content-type") || "";
      const data = ct.includes("application/json") ? await res.json() : { detail: await res.text() };
      if (!res.ok) {
        throw new Error(data?.detail || data?.error || `Request failed (${res.status})`);
      }
      return data;
    } catch (err) {
      if (err?.name === "AbortError") {
        throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s. Please try again.`);
      }
      throw err;
    } finally {
      if (timer) window.clearTimeout(timer);
    }
  }

  function showIdentifyError(message) {
    $("identify-error-text").textContent = message;
    $("identify-error").hidden = false;
  }

  function clearIdentifyError() {
    $("identify-error").hidden = true;
    $("identify-error-text").textContent = "";
  }

  /* ------------------------------------------------ Tabs */
  function switchTab(tab) {
    if (tab !== "identify") {
      stopAllMedia();
    }
    state.activeTab = tab;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const isAct = btn.dataset.tab === tab;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const isAct = panel.id === `tab-${tab}`;
      panel.classList.toggle("active", isAct);
      panel.hidden = !isAct;
    });
    if (tab === "proof") {
      window.requestAnimationFrame(drawUmap);
    }
  }

  /* ------------------------------------------------ Data Loading */
  async function loadAll() {
    try {
      const [health, dashboard, clusters, config] = await Promise.all([
        apiFetch("/api/health"),
        apiFetch("/api/dashboard"),
        apiFetch("/api/clusters"),
        apiFetch("/api/config"),
      ]);
      state.health = health;
      state.dashboard = dashboard;
      state.clusters = clusters || [];
      state.config = config;

      renderHeader();
      renderSummaryStats();
      renderMysteryCards();
      renderProofSection();
    } catch (err) {
      console.error(err);
      $("ai-dot").className = "ai-dot";
      $("ai-status-text").textContent = "Offline";
      toast("Could not connect to the wildlife analysis service.", "err");
    }
  }

  function renderHeader() {
    const ready = Boolean(state.health?.adaption_ready);
    $("ai-dot").className = `ai-dot ${ready ? "ready" : ""}`;
    $("ai-status-text").textContent = ready ? "AI Ready" : "Offline";
    $("nav-mystery-badge").textContent = String(state.clusters.length || state.dashboard?.metrics?.unknown_clusters || 0);
  }

  function renderSummaryStats() {
    const m = state.dashboard?.metrics || {};
    $("stat-total").textContent = String(m.total ?? 0);
    $("stat-known").textContent = String(m.known ?? 0);
    $("stat-mystery").textContent = String(m.unknown_clusters ?? state.clusters.length ?? 0);
    $("stat-noise").textContent = String(m.noise ?? 0);
  }

  /* ------------------------------------------------ Tab 1: Plain-English Result */
  function humanVerdict(obs) {
    const habLabel = HABITAT_LABELS[obs.habitat] || titleCase(obs.habitat || "this area");
    if (obs.bucket === "known") {
      const sp = titleCase(obs.predicted_species || obs.closest_known || "Animal");
      return {
        cls: "verdict-known",
        pillCls: "badge-green",
        pillText: "Match Found",
        title: `Known Animal: ${sp}`,
        reason: obs.habitat_anomaly
          ? `This looks like a ${sp}, recorded in ${habLabel} at ${obs.elevation_m}m.`
          : `Strong match with ${sp} in our species library (${habLabel}, ${obs.elevation_m}m).`,
      };
    }
    if (obs.bucket === "noise") {
      return {
        cls: "verdict-noise",
        pillCls: "badge-slate",
        pillText: "Filtered Out",
        title: "Just Background Noise (Wind/Rain)",
        reason: "No clear animal call was heard in this recording, so it was skipped to save review time.",
      };
    }
    if (obs.bucket === "ambiguous") {
      const dets = obs.detections || [];
      const hasKnown = dets.some((d) => d.is_known);
      const hasUnknown = dets.some((d) => !d.is_known);
      return {
        cls: "verdict-ambiguous",
        pillCls: "badge-rose",
        pillText: "Needs Review",
        title: "Multiple or Mixed Signals — Needs Review",
        reason: hasKnown && hasUnknown
          ? "We detected a known animal calling at the same time as an unfamiliar sound. A scientist should listen closely."
          : "The sound and photo gave mixed clues, so we flagged this recording for a quick human check.",
      };
    }
    return {
      cls: "verdict-unknown",
      pillCls: "badge-amber",
      pillText: "Unknown Species",
      title: "Mystery Animal Detected",
      reason: "This recording sounds like real wildlife, but it doesn't match any animal in our known species library.",
    };
  }

  function friendlyMode(mode) {
    if (!mode) return "";
    if (/multimodal conflict/i.test(mode)) return "Mixed sound & photo";
    if (/overlap/i.test(mode)) return "Overlapping calls";
    if (/image-only/i.test(mode)) return "Photo analysis";
    if (/audio-only/i.test(mode)) return "Sound analysis";
    if (/multimodal/i.test(mode)) return "Sound & photo";
    if (/noise/i.test(mode)) return "Background filter";
    return mode;
  }

  function friendlyBandCall(det) {
    const bandRaw = String(det.band || "");
    let range = "Call";
    if (/low/i.test(bandRaw)) range = "Low-pitch call";
    else if (/mid/i.test(bandRaw)) range = "Mid-range call";
    else if (/high/i.test(bandRaw)) range = "High-pitch call";

    const match = String(det.label || "").match(/(?:KNOWN:\s*|UNKNOWN\s*\()([a-zA-Z_ ]+)/i);
    const sp = match ? titleCase(match[1].trim()) : "";
    if (det.is_known && sp) return `${range}: ${sp}`;
    return sp ? `${range}: Unfamiliar (similar to ${sp})` : `${range}: Unfamiliar animal`;
  }

  function cleanBriefForDisplay(text) {
    if (!text) return "";
    const trimmed = text.trim();
    if (trimmed === "ADAPTION_API_KEY missing in .env" || trimmed.startsWith("Adaption AI error:")) {
      return "";
    }
    return trimmed;
  }

  function renderResultCard(data) {
    const obs = data.observation;
    if (!obs) return;

    const v = humanVerdict(obs);
    const card = $("result-card");
    card.className = `card result-card ${v.cls}`;
    card.hidden = false;

    const pill = $("res-pill");
    pill.className = `result-verdict-pill ${v.pillCls}`;
    pill.textContent = v.pillText;

    $("res-mode").textContent = friendlyMode(obs.mode);
    $("res-title").textContent = v.title;
    $("res-reason").textContent = v.reason;
    $("res-anomaly").hidden = !obs.habitat_anomaly;

    const mediaParts = [];
    if (obs.spectrogram_url) {
      mediaParts.push(`
        <div class="media-frame">
          <div class="media-caption">Sound Map</div>
          <img src="${esc(obs.spectrogram_url)}" alt="Sound map of analyzed recording" class="zoomable" />
        </div>
      `);
    }
    if (obs.image_url) {
      mediaParts.push(`
        <div class="media-frame">
          <div class="media-caption">Uploaded Photo</div>
          <img src="${esc(obs.image_url)}" alt="Uploaded wildlife photo" class="zoomable" />
        </div>
      `);
    }
    const mediaEl = $("res-media");
    if (mediaParts.length) {
      mediaEl.innerHTML = mediaParts.join("");
      mediaEl.hidden = false;
    } else {
      mediaEl.innerHTML = "";
      mediaEl.hidden = true;
    }

    const dets = obs.detections || [];
    const callsEl = $("res-calls");
    if (dets.length) {
      callsEl.innerHTML = dets.map((d) => `
        <span class="call-pill">
          <span class="call-dot" style="background:${esc(d.color || (d.is_known ? "#22c55e" : "#f59e0b"))}"></span>
          <span>${esc(friendlyBandCall(d))}</span>
        </span>
      `).join("");
      callsEl.hidden = false;
    } else {
      callsEl.innerHTML = "";
      callsEl.hidden = true;
    }

    const briefText = cleanBriefForDisplay(data.ai_brief || obs.ai_brief || "");
    if (briefText) {
      $("res-notes").innerHTML = renderMarkdown(briefText);
      $("res-notes-box").hidden = false;
    } else {
      $("res-notes").innerHTML = "";
      $("res-notes-box").hidden = true;
    }

    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function integrateNewObservation(data) {
    if (data.observation && state.dashboard) {
      state.dashboard.observations.unshift(data.observation);
    }
    if (data.metrics && state.dashboard) {
      state.dashboard.metrics = { ...state.dashboard.metrics, ...data.metrics };
    }
    renderSummaryStats();
    renderLogCounts();
    renderLogTable();
    renderResultCard(data);
  }

  /* ------------------------------------------------ Tab 2: Mystery Animals */
  function priorityMeta(score) {
    const val = Number(score || 0);
    if (val >= 0.7) return { label: "High Priority", cls: "badge-amber" };
    if (val >= 0.5) return { label: "Medium Priority", cls: "badge-neutral" };
    return { label: "Low Priority", cls: "badge-slate" };
  }

  function statusMeta(status) {
    switch (status) {
      case "confirmed_new": return { label: "Confirmed New Species", cls: "badge-green" };
      case "relabeled": return { label: "Matched to Known", cls: "badge-green" };
      case "dismissed_noise": return { label: "Dismissed", cls: "badge-slate" };
      default: return { label: "Needs Verification", cls: "badge-amber" };
    }
  }

  function renderMysteryCards() {
    const wrap = $("mystery-list");
    const clusters = state.clusters || [];
    if (!clusters.length) {
      wrap.innerHTML = `<div class="empty-card">No mystery animal groups have been found yet.</div>`;
      return;
    }

    wrap.innerHTML = clusters.map((c, idx) => {
      const cid = c.cluster_id;
      const isAudio = c.modality === "audio";
      const rankNum = idx + 1;
      const defaultName = isAudio ? `Mystery Sound #${rankNum}` : `Mystery Photo #${rankNum}`;
      const displayTitle = c.confirmed_label ? titleCase(c.confirmed_label) : defaultName;
      const pInfo = priorityMeta(c.priority_score);
      const sInfo = statusMeta(c.status);
      const kindText = isAudio ? "Audio recordings" : "Photo sightings";
      const timesText = c.sightings === 1 ? "1 time" : `${c.sightings} times`;
      const briefText = cleanBriefForDisplay(c.ai_brief || "");

      const notesHtml = briefText
        ? `<div class="ai-notes-box">
             <div class="notes-heading">AI Field Notes</div>
             <div class="formatted-text">${renderMarkdown(briefText)}</div>
           </div>`
        : `<div class="ai-notes-box" style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
             <span class="muted small">No AI field notes generated for this group yet.</span>
             <button class="btn btn-subtle btn-sm" type="button" data-gen-notes="${cid}">Generate AI Notes</button>
           </div>`;

      return `
        <article class="card mystery-card" data-cid="${cid}">
          <div class="mystery-top">
            <div>
              <h2 class="mystery-title">${esc(displayTitle)}</h2>
              <div class="mystery-meta">Detected ${esc(timesText)} &bull; ${esc(kindText)}</div>
            </div>
            <div class="mystery-badges">
              <span class="status-badge ${pInfo.cls}">${pInfo.label}</span>
              <span class="status-badge ${sInfo.cls}">${sInfo.label}</span>
            </div>
          </div>

          ${notesHtml}

          <div class="mystery-verify">
            <input type="text" class="control control-sm" data-name-input="${cid}" value="${esc(c.confirmed_label || "")}" placeholder="Enter species name (optional)" />
            <button type="button" class="btn btn-green-soft btn-sm" data-verify="confirm_new" data-cid="${cid}">Confirm New Species</button>
            <button type="button" class="btn btn-subtle btn-sm" data-verify="relabel" data-cid="${cid}">Known Animal</button>
            <button type="button" class="btn btn-subtle btn-sm" data-verify="dismiss_noise" data-cid="${cid}">Not an Animal</button>
          </div>

          <details class="tech-details">
            <summary>Show recording IDs &amp; scores</summary>
            <div class="tech-details-body">
              <div>cluster_id: <strong>${cid}</strong> &nbsp;|&nbsp; avg_novelty: <strong>${fmtNum(c.avg_novelty, 3)}</strong> &nbsp;|&nbsp; priority_score: <strong>${fmtNum(c.priority_score, 3)}</strong></div>
              <div class="id-chip-row">
                ${(c.sample_obs_ids || []).map((oid) => `<span class="id-chip">${esc(oid)}</span>`).join("")}
              </div>
            </div>
          </details>
        </article>
      `;
    }).join("");

    wrap.querySelectorAll("[data-gen-notes]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const cid = Number(btn.dataset.genNotes);
        const orig = btn.textContent;
        btn.disabled = true;
        btn.textContent = "Generating...";
        try {
          const data = await apiFetch(`/api/cluster-brief/${cid}`, { method: "POST" });
          if (!data.ok) {
            toast("AI notes are unavailable right now.", "warn");
          } else {
            const target = state.clusters.find((x) => x.cluster_id === cid);
            if (target) target.ai_brief = data.ai_brief;
            renderMysteryCards();
            toast("AI field notes added.", "ok");
          }
        } catch (err) {
          toast(`Could not generate notes: ${err.message}`, "err");
        } finally {
          btn.disabled = false;
          btn.textContent = orig;
        }
      });
    });

    wrap.querySelectorAll("[data-verify]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const cid = Number(btn.dataset.cid);
        const action = btn.dataset.verify;
        const input = wrap.querySelector(`[data-name-input="${cid}"]`);
        const label = input ? input.value.trim() : "";

        if (action === "relabel" && !label) {
          toast("Enter the known species name first.", "warn");
          if (input) input.focus();
          return;
        }

        btn.disabled = true;
        try {
          const res = await apiFetch("/api/scientist-action", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ cluster_id: cid, action, label }),
          });
          const idx = state.clusters.findIndex((x) => x.cluster_id === cid);
          if (idx !== -1 && res.cluster) state.clusters[idx] = res.cluster;
          renderMysteryCards();
          toast(`Saved: ${statusMeta(res.cluster?.status).label}.`, "ok");
        } catch (err) {
          toast(`Could not save review: ${err.message}`, "err");
          btn.disabled = false;
        }
      });
    });
  }

  /* ------------------------------------------------ Tab 3: Ask AI */
  function appendBubble(kind, text) {
    const welcome = $("chat-welcome");
    if (welcome) welcome.remove();

    const el = document.createElement("div");
    if (kind === "user") {
      el.className = "bubble bubble-user";
      el.textContent = text;
    } else if (kind === "error") {
      el.className = "bubble bubble-error";
      el.textContent = text;
    } else {
      el.className = "bubble bubble-ai formatted-text";
      el.innerHTML = renderMarkdown(text);
    }
    const thread = $("chat-thread");
    thread.appendChild(el);
    thread.scrollTop = thread.scrollHeight;
  }

  async function askAssistant(question) {
    const q = question.trim();
    if (!q || state.chatBusy) return;
    state.chatBusy = true;
    $("btn-chat-send").disabled = true;
    $("btn-chat-send").textContent = "Thinking...";
    appendBubble("user", q);
    $("chat-input").value = "";

    try {
      const payload = { question: q };
      if (state.chatPrevId) payload.previous_response_id = state.chatPrevId;
      const data = await apiFetch("/api/copilot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (data.ok === false) {
        appendBubble("error", "The assistant is offline right now. Check that AI access is configured.");
      } else {
        if (data.response_id) state.chatPrevId = data.response_id;
        appendBubble("ai", data.answer || "No answer returned.");
      }
    } catch (err) {
      appendBubble("error", err.message);
    } finally {
      state.chatBusy = false;
      $("btn-chat-send").disabled = false;
      $("btn-chat-send").textContent = "Send";
    }
  }

  function resetChat() {
    state.chatPrevId = null;
    $("chat-thread").innerHTML = `
      <div class="chat-welcome" id="chat-welcome">
        <p class="welcome-title">Try asking:</p>
        <div class="question-chips">
          <button class="chip" type="button" data-question="Which mystery animal should scientists check first?">
            Which mystery animal should scientists check first?
          </button>
          <button class="chip" type="button" data-question="How many wind and rain recordings were filtered out?">
            How many wind and rain recordings were filtered out?
          </button>
          <button class="chip" type="button" data-question="Are there any animals found in an unusual location?">
            Are there any animals found in an unusual location?
          </button>
        </div>
      </div>
    `;
    bindStarterChips();
  }

  function bindStarterChips() {
    document.querySelectorAll("[data-question]").forEach((chip) => {
      chip.addEventListener("click", () => askAssistant(chip.dataset.question));
    });
  }

  /* ------------------------------------------------ Tab 4: ML Proof */
  function renderProofSection() {
    const m = state.dashboard?.metrics || {};
    const ev = state.dashboard?.eval_metrics || {};
    const sil = m.silhouette_score ?? ev.silhouette_score;
    const pur = m.avg_cluster_purity ?? ev.avg_cluster_purity;
    $("proof-silhouette").textContent = sil !== undefined && sil !== null ? Number(sil).toFixed(3) : "—";
    $("proof-purity").textContent = pur !== undefined && pur !== null ? Number(pur).toFixed(1) : "—";
    $("proof-roc").textContent = ev.noise_gate_roc_auc !== undefined ? Number(ev.noise_gate_roc_auc).toFixed(4) : "—";
    if (ev.audio_open_set_unknown_recall !== undefined && ev.vision_open_set_unknown_recall !== undefined) {
      $("proof-recall").textContent = fmtPct((Number(ev.audio_open_set_unknown_recall) + Number(ev.vision_open_set_unknown_recall)) / 2);
    }

    renderChartTab();
    renderUmapLegend();
    if (state.activeTab === "proof") drawUmap();
    renderLogCounts();
    renderLogTable();
    renderConfig();
  }

  function renderChartTab() {
    const info = CHARTS[state.chartTab] || CHARTS.umap;
    const img = $("colab-chart-img");
    img.src = info.src;
    img.alt = info.alt;
    $("colab-chart-caption").textContent = info.caption(state.dashboard?.eval_metrics || {});
  }

  function renderUmapLegend() {
    const pts = state.dashboard?.umap_points || [];
    const counts = {};
    pts.forEach((p) => { counts[p.cluster_id] = (counts[p.cluster_id] || 0) + 1; });
    const cids = Array.from(new Set(pts.map((p) => p.cluster_id))).sort((a, b) => a - b);

    $("umap-legend").innerHTML = cids.map((cid) => {
      const lbl = cid < 0 ? "Noise (-1)" : `Cluster ${cid}`;
      const active = state.highlightedCluster === cid ? "active" : "";
      return `<button type="button" class="legend-pill ${active}" data-cid="${cid}">
        <span class="call-dot" style="background:${clusterColor(cid)}"></span>
        <span class="mono">${lbl}</span>
        <span class="muted">(${counts[cid]})</span>
      </button>`;
    }).join("");

    $("umap-legend").querySelectorAll(".legend-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        const cid = Number(pill.dataset.cid);
        state.highlightedCluster = state.highlightedCluster === cid ? null : cid;
        renderUmapLegend();
        drawUmap();
      });
    });
  }

  function drawSubPlot(ctx, pts, box, title) {
    const padL = 44, padR = 18, padT = 30, padB = 32;
    const x0 = box.x + padL;
    const y0 = box.y + padT;
    const w = Math.max(40, box.w - padL - padR);
    const h = Math.max(40, box.h - padT - padB);

    ctx.strokeStyle = "#1f252e";
    ctx.lineWidth = 1;
    ctx.strokeRect(x0, y0, w, h);

    ctx.fillStyle = "#a9b4c2";
    ctx.font = '600 11px "JetBrains Mono", Consolas, monospace';
    ctx.textAlign = "left";
    ctx.fillText(title, x0, box.y + 18);

    if (!pts.length) {
      ctx.fillStyle = "#768390";
      ctx.font = '13px "Segoe UI", system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("No points in this modality", x0 + w / 2, y0 + h / 2);
      return;
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    pts.forEach((p) => {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    });
    const dx = Math.max(1e-3, maxX - minX);
    const dy = Math.max(1e-3, maxY - minY);
    minX -= dx * 0.14; maxX += dx * 0.14;
    minY -= dy * 0.16; maxY += dy * 0.16;

    const mapX = (v) => x0 + ((v - minX) / (maxX - minX)) * w;
    const mapY = (v) => y0 + h - ((v - minY) / (maxY - minY)) * h;

    ctx.font = '10px "JetBrains Mono", Consolas, monospace';
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      const gx = x0 + f * w;
      const gy = y0 + f * h;
      ctx.strokeStyle = "#151a22";
      ctx.beginPath();
      ctx.moveTo(gx, y0); ctx.lineTo(gx, y0 + h);
      ctx.moveTo(x0, gy); ctx.lineTo(x0 + w, gy);
      ctx.stroke();

      ctx.fillStyle = "#768390";
      ctx.textAlign = "center";
      ctx.fillText((minX + f * (maxX - minX)).toFixed(0), gx, y0 + h + 14);
      ctx.textAlign = "right";
      ctx.fillText((maxY - f * (maxY - minY)).toFixed(0), x0 - 6, gy + 3);
    }

    ctx.fillStyle = "#768390";
    ctx.textAlign = "center";
    ctx.fillText("UMAP-1", x0 + w / 2, y0 + h + 26);

    const groups = {};
    pts.forEach((p) => {
      if (p.cluster_id < 0) return;
      if (!groups[p.cluster_id]) groups[p.cluster_id] = { sx: 0, sy: 0, n: 0 };
      groups[p.cluster_id].sx += p.x;
      groups[p.cluster_id].sy += p.y;
      groups[p.cluster_id].n += 1;
    });

    pts.forEach((p) => {
      const px = mapX(p.x);
      const py = mapY(p.y);
      const dimmed = state.highlightedCluster !== null && state.highlightedCluster !== p.cluster_id;
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, Math.PI * 2);
      ctx.globalAlpha = dimmed ? 0.2 : 0.92;
      ctx.fillStyle = clusterColor(p.cluster_id);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#0d1117";
      ctx.stroke();
      ctx.globalAlpha = 1;
      state.hitPoints.push({ px, py, r: 9, point: p });
    });

    Object.entries(groups).forEach(([cidStr, g]) => {
      const cid = Number(cidStr);
      const cx = mapX(g.sx / g.n);
      const cy = mapY(g.sy / g.n);
      const lbl = `C${cid} (n=${g.n})`;
      const dimmed = state.highlightedCluster !== null && state.highlightedCluster !== cid;
      ctx.globalAlpha = dimmed ? 0.25 : 0.95;
      ctx.font = '600 10px "JetBrains Mono", Consolas, monospace';
      const tw = ctx.measureText(lbl).width;
      const lx = Math.min(Math.max(cx - tw / 2 - 4, x0 + 2), x0 + w - tw - 10);
      const ly = cy > y0 + 26 ? cy - 22 : cy + 12;
      ctx.fillStyle = "#161b22";
      ctx.strokeStyle = clusterColor(cid);
      ctx.fillRect(lx, ly, tw + 8, 15);
      ctx.strokeRect(lx, ly, tw + 8, 15);
      ctx.fillStyle = "#e6edf3";
      ctx.textAlign = "left";
      ctx.fillText(lbl, lx + 4, ly + 11);
      ctx.globalAlpha = 1;
    });
  }

  function drawUmap() {
    const canvas = $("umap-canvas");
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0d1117";
    ctx.fillRect(0, 0, rect.width, rect.height);
    state.hitPoints = [];

    const allPts = state.dashboard?.umap_points || [];
    const audPts = allPts.filter((p) => p.modality === "audio");
    const imgPts = allPts.filter((p) => p.modality === "image");

    if (state.umapMod === "all") {
      const half = Math.floor(rect.width / 2);
      ctx.strokeStyle = "#1f252e";
      ctx.beginPath();
      ctx.moveTo(half, 10);
      ctx.lineTo(half, rect.height - 10);
      ctx.stroke();
      drawSubPlot(ctx, audPts, { x: 0, y: 0, w: half, h: rect.height }, `AUDIO — CLAP (${audPts.length})`);
      drawSubPlot(ctx, imgPts, { x: half, y: 0, w: rect.width - half, h: rect.height }, `IMAGE — BioVITA (${imgPts.length})`);
      $("umap-foot").textContent = `${allPts.length} unknown embeddings (${audPts.length} audio · ${imgPts.length} image)`;
    } else if (state.umapMod === "audio") {
      drawSubPlot(ctx, audPts, { x: 0, y: 0, w: rect.width, h: rect.height }, `AUDIO Unknowns — CLAP UMAP + HDBSCAN (${audPts.length})`);
      $("umap-foot").textContent = `${audPts.length} audio embeddings`;
    } else {
      drawSubPlot(ctx, imgPts, { x: 0, y: 0, w: rect.width, h: rect.height }, `IMAGE Unknowns — BioVITA UMAP + HDBSCAN (${imgPts.length})`);
      $("umap-foot").textContent = `${imgPts.length} image embeddings`;
    }
  }

  function bucketBadgeClass(bucket) {
    if (bucket === "known") return "badge-green";
    if (bucket === "unknown") return "badge-amber";
    if (bucket === "ambiguous") return "badge-rose";
    if (bucket === "noise") return "badge-slate";
    return "badge-neutral";
  }

  function renderLogCounts() {
    const obs = state.dashboard?.observations || [];
    $("log-heading").textContent = `All ${obs.length} Recordings Log`;
    $("fcount-all").textContent = String(obs.length);
    ["known", "unknown", "noise", "ambiguous"].forEach((b) => {
      $(`fcount-${b}`).textContent = String(obs.filter((o) => o.bucket === b).length);
    });
  }

  function renderLogTable() {
    const q = state.logSearch.trim().toLowerCase();
    const rows = (state.dashboard?.observations || []).filter((o) => {
      if (state.bucketFilter !== "all" && o.bucket !== state.bucketFilter) return false;
      if (q) {
        const hay = [o.obs_id, o.predicted_species, o.closest_known, o.mode, o.habitat, o.reason].join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (!rows.length) {
      $("log-tbody").innerHTML = `<tr><td colspan="7" class="muted" style="text-align:center;padding:18px;">No matching recordings.</td></tr>`;
      return;
    }

    $("log-tbody").innerHTML = rows.map((o) => {
      const sp = o.predicted_species || o.closest_known || "—";
      const sim = o.similarity !== null && o.similarity !== undefined ? `${fmtNum(o.similarity, 3)} / ${fmtNum(o.margin, 3)}` : "—";
      const cl = o.cluster_id === null || o.cluster_id === undefined ? "—" : (o.cluster_id < 0 ? "-1" : `C${o.cluster_id}`);
      const anom = o.habitat_anomaly ? ` <span class="status-badge badge-rose">Anomaly</span>` : "";
      return `
        <tr data-open-obs="${esc(o.obs_id)}">
          <td class="mono">${esc(o.obs_id)}</td>
          <td><span class="status-badge ${bucketBadgeClass(o.bucket)}">${esc(o.bucket)}</span></td>
          <td>${esc(sp)}</td>
          <td class="mono">${sim}</td>
          <td>${esc(o.mode || "—")}</td>
          <td>${esc(o.habitat || "—")} <span class="mono muted">${o.elevation_m ?? "—"}m</span>${anom}</td>
          <td class="mono">${cl}</td>
        </tr>
      `;
    }).join("");

    $("log-tbody").querySelectorAll("[data-open-obs]").forEach((tr) => {
      tr.addEventListener("click", () => openObsModal(tr.dataset.openObs));
    });
  }

  function openObsModal(obsId) {
    const obs = (state.dashboard?.observations || []).find((o) => o.obs_id === obsId);
    if (!obs) return;

    $("modal-obs-id").textContent = obs.obs_id;
    const b = $("modal-bucket");
    b.className = `status-badge ${bucketBadgeClass(obs.bucket)}`;
    b.textContent = obs.bucket;

    const cEl = $("modal-cluster");
    if (obs.cluster_id !== null && obs.cluster_id !== undefined) {
      cEl.textContent = obs.cluster_id < 0 ? "cluster -1" : `cluster ${obs.cluster_id}`;
      cEl.hidden = false;
    } else {
      cEl.hidden = true;
    }

    const media = [];
    if (obs.spectrogram_url) {
      media.push(`<div class="media-frame"><div class="media-caption">Mel-Spectrogram</div><img src="${esc(obs.spectrogram_url)}" alt="Spectrogram ${esc(obs.obs_id)}" class="zoomable" /></div>`);
    }
    if (obs.image_url) {
      media.push(`<div class="media-frame"><div class="media-caption">Uploaded Photo</div><img src="${esc(obs.image_url)}" alt="Photo ${esc(obs.obs_id)}" class="zoomable" /></div>`);
    }
    $("modal-media").innerHTML = media.join("");

    const metrics = [
      ["Predicted", obs.predicted_species || "—"],
      ["Closest Known", obs.closest_known || "—"],
      ["Similarity", fmtNum(obs.similarity, 4)],
      ["Margin", fmtNum(obs.margin, 4)],
      ["p_biophony", fmtNum(obs.p_biophony, 4)],
      ["audio_flatness", fmtNum(obs.audio_flatness, 4)],
      ["Habitat", obs.habitat || "—"],
      ["Elevation", obs.elevation_m !== null && obs.elevation_m !== undefined ? `${obs.elevation_m}m` : "—"],
      ["Anomaly", obs.habitat_anomaly ? "true" : "false"],
    ];
    $("modal-metrics").innerHTML = metrics.map(([k, v]) => `
      <div class="metric-box"><div class="metric-k">${esc(k)}</div><div class="metric-v">${esc(v)}</div></div>
    `).join("");

    $("modal-reason-text").textContent = obs.reason || "—";

    const dets = obs.detections || [];
    if (dets.length) {
      $("modal-detections").innerHTML = dets.map((d) => `
        <span class="call-pill mono" style="font-size:12px;">
          <span class="call-dot" style="background:${esc(d.color || "#38bdf8")}"></span>
          <span>${esc(d.band)} · ${esc(d.label)}</span>
        </span>
      `).join("");
      $("modal-detections-wrap").hidden = false;
    } else {
      $("modal-detections-wrap").hidden = true;
    }

    $("obs-modal").hidden = false;
  }

  function renderConfig() {
    const cfg = state.config;
    if (!cfg) return;
    const th = cfg.thresholds || {};
    const cl = cfg.clustering || {};
    const v = th.vision_sim ?? 0.79;
    const a = th.audio_sim ?? 0.81;
    const n = th.noise_prob_th ?? 0.5;
    const m = cl.min_cluster_size ?? 3;

    $("cfg-vision-sim").value = v;
    $("lbl-vision-sim").textContent = Number(v).toFixed(2);
    $("cfg-audio-sim").value = a;
    $("lbl-audio-sim").textContent = Number(a).toFixed(2);
    $("cfg-noise-th").value = n;
    $("lbl-noise-th").textContent = Number(n).toFixed(2);
    $("cfg-min-cs").value = m;
    $("lbl-min-cs").textContent = String(m);
    $("config-readonly").textContent = `vision_margin=${th.vision_margin ?? "—"} · audio_margin=${th.audio_margin ?? "—"} · wind_flatness=${th.wind_flatness ?? "—"} · umap_n_neighbors=${cl.umap_n_neighbors ?? "—"}`;
    $("config-tag").textContent = `vision=${Number(v).toFixed(2)} audio=${Number(a).toFixed(2)} noise=${Number(n).toFixed(2)}`;
  }

  /* ------------------------------------------------ Upload Box Helpers */
  function syncUploadBox(inputId, boxId, labelId, clearId, defaultHint) {
    const inp = $(inputId);
    const box = $(boxId);
    const lbl = $(labelId);
    const clr = $(clearId);
    const update = () => {
      const f = inp.files[0];
      if (f) {
        box.classList.add("has-file");
        lbl.textContent = f.name;
        clr.hidden = false;
      } else {
        box.classList.remove("has-file");
        lbl.textContent = defaultHint;
        clr.hidden = true;
      }
    };
    inp.addEventListener("change", update);
    clr.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      inp.value = "";
      update();
    });

    ["dragenter", "dragover"].forEach((evt) => {
      box.addEventListener(evt, (e) => {
        e.preventDefault();
        box.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evt) => {
      box.addEventListener(evt, (e) => {
        e.preventDefault();
        box.classList.remove("drag-over");
      });
    });
    box.addEventListener("drop", (e) => {
      const files = e.dataTransfer?.files;
      if (files && files.length) {
        inp.files = files;
        update();
      }
    });
  }

  /* ------------------------------------------------ Live Camera & 16kHz WAV Mic */
  function stopAutoScan() {
    if (state.autoScanTimer) {
      window.clearInterval(state.autoScanTimer);
      state.autoScanTimer = null;
    }
    const chk = $("chk-auto-scan");
    if (chk) chk.checked = false;
  }

  function stopCamera() {
    stopAutoScan();
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    const video = $("camera-video");
    if (video) video.srcObject = null;
    $("camera-overlay").hidden = false;
    $("camera-overlay-text").textContent = "Open your camera to scan wildlife live";
    $("lens-scan-line").hidden = true;
    $("btn-scan-now").disabled = true;
    $("btn-stop-camera").hidden = true;
    $("btn-retake-camera").hidden = true;
    $("camera-preview").hidden = true;
  }

  async function startCamera() {
    clearIdentifyError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("camera-overlay-text").textContent = "Live camera isn't supported in this browser. Use 'Upload file manually' below.";
      return;
    }
    stopCamera();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      state.cameraStream = stream;
      const video = $("camera-video");
      video.srcObject = stream;
      await video.play();
      $("camera-overlay").hidden = true;
      $("camera-preview").hidden = true;
      $("lens-scan-line").hidden = false;
      $("btn-scan-now").disabled = false;
      $("btn-stop-camera").hidden = false;
      $("btn-retake-camera").hidden = true;
    } catch (err) {
      const msg = err?.name === "NotAllowedError"
        ? "Camera permission denied. Allow camera access or use 'Upload file manually'."
        : `Could not open camera: ${err.message}`;
      $("camera-overlay-text").textContent = msg;
      $("camera-overlay").hidden = false;
      showIdentifyError(msg);
    }
  }

  function flashShutter() {
    const flash = $("lens-flash");
    flash.classList.add("flash");
    window.setTimeout(() => flash.classList.remove("flash"), 170);
  }

  function captureVideoFrameBlob(maxWidth = 640) {
    const video = $("camera-video");
    const canvas = $("camera-canvas");
    const vw = video.videoWidth || 640;
    const vh = video.videoHeight || 480;
    const scale = Math.min(1, maxWidth / vw);
    const cw = Math.max(1, Math.round(vw * scale));
    const ch = Math.max(1, Math.round(vh * scale));
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, cw, ch);
    const previewUrl = canvas.toDataURL("image/jpeg", 0.82);
    return new Promise((resolve, reject) => {
      canvas.toBlob(
        (blob) => {
          if (!blob) reject(new Error("Failed to capture image frame."));
          else resolve({ blob, previewUrl });
        },
        "image/jpeg",
        0.82
      );
    });
  }

  async function scanCameraNow(isAuto = false) {
    if (!state.cameraStream || state.isAnalyzing) return;
    clearIdentifyError();
    state.isAnalyzing = true;
    const btn = $("btn-scan-now");
    btn.disabled = true;
    btn.textContent = "Scanning image...";

    try {
      const { blob, previewUrl } = await captureVideoFrameBlob(640);
      flashShutter();
      if (!isAuto) {
        const preview = $("camera-preview");
        preview.src = previewUrl;
        preview.hidden = false;
        $("btn-retake-camera").hidden = false;
      }

      const fd = new FormData();
      fd.append("image", blob, "live_scan.jpg");
      fd.append("habitat", $("input-habitat").value);
      fd.append("elevation_m", $("input-elevation").value || "1500");
      fd.append("generate_brief", "false");

      const data = await apiFetch("/api/analyze", { method: "POST", body: fd }, ANALYZE_TIMEOUT_MS);
      integrateNewObservation(data);
      if (!isAuto) toast("Snapshot scanned.", "ok");
    } catch (err) {
      showIdentifyError(err.message || "Image scan failed.");
      if (isAuto) stopAutoScan();
    } finally {
      state.isAnalyzing = false;
      btn.textContent = "Scan Now";
      btn.disabled = !state.cameraStream;
    }
  }

  function downsampleTo16k(floatSamples, inputRate, targetRate = TARGET_WAV_SR) {
    if (inputRate === targetRate) return floatSamples;
    const ratio = inputRate / targetRate;
    const outLen = Math.max(1, Math.round(floatSamples.length / ratio));
    const result = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = floatSamples[idx] || 0;
      const s1 = floatSamples[Math.min(idx + 1, floatSamples.length - 1)] || s0;
      result[i] = s0 + (s1 - s0) * frac;
    }
    return result;
  }

  function encodeWav16kMono(chunks, inputRate) {
    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    const samples = downsampleTo16k(merged, inputRate, TARGET_WAV_SR);
    const dataLength = samples.length * 2;
    const buffer = new ArrayBuffer(44 + dataLength);
    const view = new DataView(buffer);

    const writeStr = (pos, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + dataLength, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);           // PCM chunk size
    view.setUint16(20, 1, true);            // PCM format
    view.setUint16(22, 1, true);            // Mono (1 channel)
    view.setUint32(24, TARGET_WAV_SR, true);// 16000 Hz
    view.setUint32(28, TARGET_WAV_SR * 2, true); // Byte rate
    view.setUint16(32, 2, true);            // Block align
    view.setUint16(34, 16, true);           // 16-bit samples
    writeStr(36, "data");
    view.setUint32(40, dataLength, true);

    let byteOffset = 44;
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(byteOffset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      byteOffset += 2;
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function clearWaveform() {
    const canvas = $("mic-waveform");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#161b22";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "#262c36";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, canvas.height / 2);
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();
  }

  function drawWaveformFrame() {
    if (!state.micRecording || !state.micAnalyser) return;
    const canvas = $("mic-waveform");
    const ctx = canvas.getContext("2d");
    const bins = new Uint8Array(state.micAnalyser.frequencyBinCount);
    state.micAnalyser.getByteTimeDomainData(bins);

    ctx.fillStyle = "#161b22";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#f59e0b";
    ctx.beginPath();

    const slice = canvas.width / bins.length;
    let x = 0;
    for (let i = 0; i < bins.length; i++) {
      const v = bins[i] / 128.0;
      const y = (v * canvas.height) / 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      x += slice;
    }
    ctx.lineTo(canvas.width, canvas.height / 2);
    ctx.stroke();

    state.micRafId = window.requestAnimationFrame(drawWaveformFrame);
  }

  function releaseMicResources() {
    if (state.micCountdownTimer) {
      window.clearInterval(state.micCountdownTimer);
      state.micCountdownTimer = null;
    }
    if (state.micRafId) {
      window.cancelAnimationFrame(state.micRafId);
      state.micRafId = null;
    }
    try { state.micProcessor?.disconnect(); } catch {}
    try { state.micSource?.disconnect(); } catch {}
    try { state.micSilentGain?.disconnect(); } catch {}
    state.micProcessor = null;
    state.micSource = null;
    state.micSilentGain = null;
    state.micAnalyser = null;

    if (state.micAudioCtx) {
      state.micAudioCtx.close().catch(() => {});
      state.micAudioCtx = null;
    }
    if (state.micStream) {
      state.micStream.getTracks().forEach((t) => t.stop());
      state.micStream = null;
    }
    state.micRecording = false;
  }

  function resetMicUi() {
    const btn = $("btn-mic-listen");
    btn.classList.remove("recording");
    btn.disabled = false;
    $("mic-btn-label").textContent = "Start Listening";
    $("mic-timer").textContent = "Tap to listen for 5 seconds";
    clearWaveform();
  }

  async function stopMicAndAnalyze() {
    if (!state.micRecording) return;
    const chunks = state.micChunks;
    const sampleRate = state.micSampleRate;
    state.micChunks = [];
    releaseMicResources();

    const btn = $("btn-mic-listen");
    btn.classList.remove("recording");
    btn.disabled = true;
    $("mic-btn-label").textContent = "Analyzing sound...";
    $("mic-timer").textContent = "Encoding 16kHz audio and analyzing...";
    clearWaveform();
    clearIdentifyError();

    try {
      const wavBlob = encodeWav16kMono(chunks, sampleRate);
      if (wavBlob.size <= 44) {
        throw new Error("Captured audio was empty. Please speak or play a sound near the mic.");
      }
      const fd = new FormData();
      fd.append("audio", wavBlob, "live_capture.wav");
      fd.append("habitat", $("input-habitat").value);
      fd.append("elevation_m", $("input-elevation").value || "1500");
      fd.append("generate_brief", "false");

      const data = await apiFetch("/api/analyze", { method: "POST", body: fd }, ANALYZE_TIMEOUT_MS);
      integrateNewObservation(data);
      toast("Live sound analyzed.", "ok");
    } catch (err) {
      showIdentifyError(err.message || "Sound analysis failed.");
    } finally {
      resetMicUi();
    }
  }

  async function startMicListening() {
    clearIdentifyError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showIdentifyError("Live microphone isn't supported in this browser. Use 'Upload file manually' below.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      if (audioCtx.state === "suspended") await audioCtx.resume();

      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;

      state.micStream = stream;
      state.micAudioCtx = audioCtx;
      state.micSource = source;
      state.micAnalyser = analyser;
      state.micProcessor = processor;
      state.micSilentGain = silentGain;
      state.micSampleRate = audioCtx.sampleRate || 48000;
      state.micChunks = [];
      state.micRecording = true;
      state.micEndsAt = Date.now() + MIC_DURATION_MS;

      processor.onaudioprocess = (event) => {
        if (!state.micRecording) return;
        const input = event.inputBuffer.getChannelData(0);
        state.micChunks.push(new Float32Array(input));
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioCtx.destination);

      const btn = $("btn-mic-listen");
      btn.classList.add("recording");
      $("mic-btn-label").textContent = "Stop & Analyze";
      $("mic-timer").textContent = "Listening... 5.0s left";

      drawWaveformFrame();
      state.micCountdownTimer = window.setInterval(() => {
        const rem = Math.max(0, state.micEndsAt - Date.now());
        $("mic-timer").textContent = `Listening... ${(rem / 1000).toFixed(1)}s left`;
        if (rem <= 0) {
          void stopMicAndAnalyze();
        }
      }, 100);
    } catch (err) {
      releaseMicResources();
      resetMicUi();
      const msg = err?.name === "NotAllowedError"
        ? "Microphone permission denied. Allow mic access or use 'Upload file manually'."
        : `Could not access microphone: ${err.message}`;
      showIdentifyError(msg);
    }
  }

  function stopAllMedia() {
    stopCamera();
    if (state.micRecording || state.micStream) {
      releaseMicResources();
      resetMicUi();
    }
  }

  function switchLiveMode(mode) {
    if (state.liveMode === mode) return;
    stopAllMedia();
    clearIdentifyError();
    state.liveMode = mode;
    document.querySelectorAll("[data-live-mode]").forEach((btn) => {
      const active = btn.dataset.liveMode === mode;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    $("live-panel-camera").hidden = mode !== "camera";
    $("live-panel-camera").classList.toggle("active", mode === "camera");
    $("live-panel-mic").hidden = mode !== "mic";
    $("live-panel-mic").classList.toggle("active", mode === "mic");
    if (mode === "mic") clearWaveform();
  }

  /* ------------------------------------------------ Bind Events */
  function bindEvents() {
    $("brand-home").addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("identify");
    });

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    $("stat-mystery-btn").addEventListener("click", () => switchTab("mystery"));
    $("identify-error-close").addEventListener("click", clearIdentifyError);

    // 2-tab live switcher
    document.querySelectorAll("[data-live-mode]").forEach((btn) => {
      btn.addEventListener("click", () => switchLiveMode(btn.dataset.liveMode));
    });

    // Camera controls
    $("btn-start-camera").addEventListener("click", () => void startCamera());
    $("btn-stop-camera").addEventListener("click", stopCamera);
    $("btn-scan-now").addEventListener("click", () => void scanCameraNow(false));
    $("btn-retake-camera").addEventListener("click", () => {
      $("camera-preview").hidden = true;
      $("btn-retake-camera").hidden = true;
    });
    $("chk-auto-scan").addEventListener("change", (e) => {
      if (e.target.checked) {
        if (!state.cameraStream) {
          e.target.checked = false;
          showIdentifyError("Start the camera first before enabling Auto-Scan.");
          return;
        }
        state.autoScanTimer = window.setInterval(() => void scanCameraNow(true), 3000);
        toast("Auto-Scan active (every 3s).", "ok");
      } else {
        stopAutoScan();
      }
    });

    // Mic control (1-tap start / tap again to stop & analyze)
    $("btn-mic-listen").addEventListener("click", () => {
      if (state.micRecording) {
        void stopMicAndAnalyze();
      } else {
        void startMicListening();
      }
    });
    clearWaveform();

    // Stop camera/mic cleanly on page unload
    window.addEventListener("beforeunload", stopAllMedia);

    // Manual upload fallback
    syncUploadBox("file-audio", "drop-audio", "audio-file-label", "clear-audio", ".wav or .mp3 recording");
    syncUploadBox("file-image", "drop-image", "image-file-label", "clear-image", ".jpg or .png photo");

    // Sample Forest Recording (1-click demo)
    $("btn-sample-demo").addEventListener("click", async () => {
      clearIdentifyError();
      const btn = $("btn-sample-demo");
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Analyzing sound...";
      try {
        const data = await apiFetch("/api/analyze-demo?generate_brief=false", { method: "POST" }, ANALYZE_TIMEOUT_MS);
        integrateNewObservation(data);
        toast("Sample forest recording analyzed.", "ok");
      } catch (err) {
        showIdentifyError(`Sample recording failed: ${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    });

    // Manual upload form fallback
    $("identify-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      clearIdentifyError();
      const aud = $("file-audio").files[0];
      const img = $("file-image").files[0];
      if (!aud && !img) {
        showIdentifyError("Choose a sound recording or photo first.");
        return;
      }
      const fd = new FormData();
      if (aud) fd.append("audio", aud);
      if (img) fd.append("image", img);
      fd.append("habitat", $("input-habitat").value);
      fd.append("elevation_m", $("input-elevation").value || "1500");
      fd.append("generate_brief", "false");

      const btn = $("btn-identify");
      btn.disabled = true;
      btn.textContent = img && !aud ? "Scanning image..." : (aud && !img ? "Analyzing sound..." : "Analyzing...");
      try {
        const data = await apiFetch("/api/analyze", { method: "POST", body: fd }, ANALYZE_TIMEOUT_MS);
        integrateNewObservation(data);
        toast("Upload analyzed.", "ok");
      } catch (err) {
        showIdentifyError(`Analysis failed: ${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Identify Uploaded File";
      }
    });

    // Ask AI
    bindStarterChips();
    $("btn-new-chat").addEventListener("click", resetChat);
    $("chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      askAssistant($("chat-input").value);
    });

    // ML Proof controls
    $("btn-recluster").addEventListener("click", async () => {
      const btn = $("btn-recluster");
      btn.disabled = true;
      btn.textContent = "Reclustering...";
      try {
        const res = await apiFetch("/api/recluster", { method: "POST" });
        await loadAll();
        toast(`Updated ${res.clusters} discovery clusters.`, "ok");
      } catch (err) {
        toast(`Recluster failed: ${err.message}`, "err");
      } finally {
        btn.disabled = false;
        btn.textContent = "Recluster Unknowns";
      }
    });

    document.querySelectorAll("[data-umap-mod]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.umapMod = btn.dataset.umapMod;
        document.querySelectorAll("[data-umap-mod]").forEach((b) => b.classList.toggle("active", b === btn));
        drawUmap();
      });
    });

    document.querySelectorAll("[data-chart-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.chartTab = btn.dataset.chartTab;
        document.querySelectorAll("[data-chart-tab]").forEach((b) => b.classList.toggle("active", b === btn));
        renderChartTab();
      });
    });

    document.querySelectorAll("[data-bucket]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.bucketFilter = btn.dataset.bucket;
        document.querySelectorAll("[data-bucket]").forEach((b) => b.classList.toggle("active", b === btn));
        renderLogTable();
      });
    });

    $("log-search").addEventListener("input", (e) => {
      state.logSearch = e.target.value;
      renderLogTable();
    });

    // UMAP Hover & Click
    const canvas = $("umap-canvas");
    const tip = $("umap-tooltip");
    const findHit = (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let hit = null, best = Infinity;
      for (const hp of state.hitPoints) {
        const d = Math.hypot(mx - hp.px, my - hp.py);
        if (d <= hp.r && d < best) { best = d; hit = hp; }
      }
      return { hit, mx, my, rect };
    };
    canvas.addEventListener("mousemove", (e) => {
      const { hit, mx, my, rect } = findHit(e);
      if (!hit) { tip.hidden = true; return; }
      const p = hit.point;
      tip.innerHTML = `<div class="mono" style="font-weight:600">${esc(p.obs_id)}</div><div class="muted">${esc(p.modality)} · cluster ${p.cluster_id}</div>`;
      tip.hidden = false;
      tip.style.left = `${Math.max(4, mx + 12 + 160 > rect.width ? mx - 162 : mx + 12)}px`;
      tip.style.top = `${Math.max(4, my + 12 + 52 > rect.height ? my - 56 : my + 12)}px`;
    });
    canvas.addEventListener("mouseleave", () => { tip.hidden = true; });
    canvas.addEventListener("click", (e) => {
      const { hit } = findHit(e);
      if (hit) openObsModal(hit.point.obs_id);
    });

    // Config sliders
    [
      ["cfg-vision-sim", "lbl-vision-sim", 2],
      ["cfg-audio-sim", "lbl-audio-sim", 2],
      ["cfg-noise-th", "lbl-noise-th", 2],
      ["cfg-min-cs", "lbl-min-cs", 0],
    ].forEach(([id, lbl, dec]) => {
      $(id).addEventListener("input", (e) => {
        $(lbl).textContent = dec > 0 ? Number(e.target.value).toFixed(dec) : String(e.target.value);
      });
    });

    $("btn-revert-config").addEventListener("click", renderConfig);
    $("config-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const res = await apiFetch("/api/config", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            thresholds: {
              vision_sim: Number($("cfg-vision-sim").value),
              audio_sim: Number($("cfg-audio-sim").value),
              noise_prob_th: Number($("cfg-noise-th").value),
            },
            clustering: {
              min_cluster_size: parseInt($("cfg-min-cs").value, 10),
            },
          }),
        });
        state.config = res.config;
        renderConfig();
        toast("Calibration thresholds saved.", "ok");
      } catch (err) {
        toast(`Could not save settings: ${err.message}`, "err");
      }
    });

    // Modals & Lightbox
    $("modal-close").addEventListener("click", () => { $("obs-modal").hidden = true; });
    $("obs-modal").addEventListener("click", (e) => {
      if (e.target === $("obs-modal")) $("obs-modal").hidden = true;
    });
    $("lightbox-close").addEventListener("click", () => { $("lightbox").hidden = true; $("lightbox-img").src = ""; });
    $("lightbox").addEventListener("click", (e) => {
      if (e.target === $("lightbox")) { $("lightbox").hidden = true; $("lightbox-img").src = ""; }
    });
    document.body.addEventListener("click", (e) => {
      if (e.target.classList && e.target.classList.contains("zoomable")) {
        $("lightbox-img").src = e.target.currentSrc || e.target.src;
        $("lightbox").hidden = false;
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        $("obs-modal").hidden = true;
        $("lightbox").hidden = true;
        $("lightbox-img").src = "";
      }
    });

    window.addEventListener("resize", () => {
      if (state.activeTab === "proof") drawUmap();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadAll();
  });
})();
