const $ = (id) => document.getElementById(id);
const charts = {};

const palette = ["#6b7280", "#4f8cff", "#18c29c"];

async function loadInfo() {
  try {
    const r = await fetch("/api/info");
    const info = await r.json();
    $("hwBadge").textContent = `${info.hardware} · ${info.threads} threads`;
    if (info.mock_mode) {
      $("mockNote").textContent = "MOCK MODE — numbers are simulated. Set ARMLLM_MODEL_PATH for real inference.";
    }
  } catch (e) {
    $("hwBadge").textContent = "offline";
  }
}

function makeBarChart(canvasId, label, labels, data, color) {
  if (charts[canvasId]) charts[canvasId].destroy();
  charts[canvasId] = new Chart($(canvasId), {
    type: "bar",
    data: {
      labels,
      datasets: [{
        label,
        data,
        backgroundColor: labels.map((_, i) => palette[i % palette.length]),
        borderRadius: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        title: { display: true, text: label, color: "#e6edf3", font: { size: 14 } },
      },
      scales: {
        x: { ticks: { color: "#8b97a7" }, grid: { display: false } },
        y: { ticks: { color: "#8b97a7" }, grid: { color: "#283041" }, beginAtZero: true },
      },
    },
  });
}

function renderSummary(data) {
  const s = data.summary || {};
  const el = $("summary");
  if (!s.best_name) { el.innerHTML = ""; return; }
  const cards = [
    { v: `${s.speedup_x ?? "—"}×`, k: `Speedup (${s.best_name} vs ${s.baseline_name})` },
    { v: `${s.memory_reduction_pct ?? "—"}%`, k: "Memory reduction" },
    { v: `${s.cost_reduction_pct ?? "—"}%`, k: "Cost-per-token reduction" },
    { v: `$${data.usd_per_hour}/hr`, k: data.hardware },
  ];
  el.innerHTML = cards.map(c => `<div class="stat"><div class="v">${c.v}</div><div class="k">${c.k}</div></div>`).join("");
}

function renderTable(data) {
  const rows = data.results.map(r => `
    <tr>
      <td>${r.name}</td>
      <td>${r.tokens_per_sec}</td>
      <td>${r.ttft_ms}</td>
      <td>${r.latency_ms}</td>
      <td>${r.memory_mb}</td>
      <td>${r.model_size_mb}</td>
      <td>$${r.cost_per_1m_tokens}</td>
      <td class="muted">${r.note || ""}</td>
    </tr>`).join("");
  $("benchTableWrap").innerHTML = `
    <table>
      <thead><tr>
        <th>Variant</th><th>tok/s</th><th>TTFT (ms)</th><th>Latency (ms)</th>
        <th>Memory (MB)</th><th>Size (MB)</th><th>$/1M tok</th><th>Note</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

async function runBenchmark() {
  const btn = $("runBench");
  btn.disabled = true;
  btn.textContent = "Running…";
  try {
    const body = {
      prompt: $("benchPrompt").value || undefined,
      max_tokens: parseInt($("benchTokens").value, 10),
      runs: parseInt($("benchRuns").value, 10),
    };
    const r = await fetch("/api/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    const labels = data.results.map(x => x.name);
    makeBarChart("tpsChart", "Throughput (tokens/sec)", labels, data.results.map(x => x.tokens_per_sec));
    makeBarChart("memChart", "Memory (MB)", labels, data.results.map(x => x.memory_mb));
    makeBarChart("costChart", "Cost per 1M tokens ($)", labels, data.results.map(x => x.cost_per_1m_tokens));
    makeBarChart("ttftChart", "Time to first token (ms)", labels, data.results.map(x => x.ttft_ms));
    renderSummary(data);
    renderTable(data);
  } catch (e) {
    alert("Benchmark failed: " + e);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run benchmark";
  }
}

function appendMsg(logId, who, text) {
  const log = $(logId);
  const div = document.createElement("div");
  div.className = "msg " + (who === "You" ? "user" : "bot");
  div.innerHTML = `<div class="who">${who}</div><div class="bubble">${text}</div>`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function sendChat() {
  const input = $("chatInput");
  const text = input.value.trim();
  if (!text) return;
  appendMsg("chatLog", "You", text);
  input.value = "";
  try {
    const r = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: [{ role: "user", content: text }], max_tokens: 200 }),
    });
    const data = await r.json();
    appendMsg("chatLog", "ArmLLM", data.choices[0].message.content);
    const m = data.armllm_metrics;
    $("chatMetrics").textContent = `${m.backend} · ${m.tokens_per_sec} tok/s · TTFT ${m.ttft_ms}ms`;
  } catch (e) {
    appendMsg("chatLog", "ArmLLM", "Error: " + e);
  }
}

async function sendAgent() {
  const input = $("agentInput");
  const text = input.value.trim();
  if (!text) return;
  appendMsg("agentLog", "You", text);
  input.value = "";
  try {
    const r = await fetch("/api/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: text }),
    });
    const data = await r.json();
    let toolNote = "";
    if (data.tool_steps && data.tool_steps.length) {
      toolNote = " <span class='muted'>[" + data.tool_steps.map(s => `${s.tool}: ${s.output}`).join(", ") + "]</span>";
    }
    appendMsg("agentLog", "Agent", data.answer + toolNote);
  } catch (e) {
    appendMsg("agentLog", "Agent", "Error: " + e);
  }
}

$("runBench").addEventListener("click", runBenchmark);
$("sendChat").addEventListener("click", sendChat);
$("sendAgent").addEventListener("click", sendAgent);
$("chatInput").addEventListener("keydown", (e) => { if (e.key === "Enter") sendChat(); });
$("agentInput").addEventListener("keydown", (e) => { if (e.key === "Enter") sendAgent(); });

loadInfo();
