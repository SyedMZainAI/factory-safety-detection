// Factory Safety Detection — front end (vanilla JS)
const $ = (s) => document.querySelector(s);
const KIND = {
  NO_HELMET: { label: "No helmet", cls: "" },
  NO_VEST: { label: "No hi-vis vest", cls: "" },
  RESTRICTED_ZONE: { label: "Entered restricted zone", cls: "" },
  SIZE_MISMATCH: { label: "Wrong garment size", cls: "" },
  GARMENT: { label: "Garment measured", cls: "info" },
};
let current = { sid: null, poll: null, since: 0 };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.remove("show"), 3500);
}

function rulesForm(fd) {
  fd.append("conf", $("#conf").value);
  fd.append("helmet", $("#ruleHelmet").checked);
  fd.append("vest", $("#ruleVest").checked);
  fd.append("zone", $("#ruleZone").checked);
  fd.append("target_size", $("#target").value);
  return fd;
}

function setStats(w, v, g) {
  $("#sWorkers").textContent = w;
  $("#sViol").textContent = v;
  $("#sGarments").textContent = g;
}

function clearLog(msg = "Violations and measurements appear here.") {
  $("#log").innerHTML = `<li class="log-empty">${esc(msg)}</li>`;
}

function addEvent({ kind, title, detail, time, snap }) {
  const log = $("#log");
  log.querySelector(".log-empty")?.remove();
  const k = KIND[kind.split(" ")[0]] || { label: kind, cls: "" };
  const li = document.createElement("li");
  li.className = `ev ${k.cls}`;
  li.innerHTML = `<div class="snap" style="${snap ? `background-image:url(${snap})` : ""}"></div>
    <div><div class="k">${esc(title || k.label)}</div><div class="d">${esc(detail)}</div><div class="t">${esc(time)}</div></div>`;
  log.prepend(li);
}

function stopStream() {
  if (current.sid) fetch(`/api/stream/${current.sid}/stop`, { method: "POST" }).catch(() => {});
  clearInterval(current.poll);
  current = { sid: null, poll: null, since: 0 };
  $("#liveDot").hidden = true;
  $("#stopBtn").hidden = true;
}

// ---------------------------------------------------------------- images
async function runImage(fd, name) {
  stopStream();
  $("#srcName").textContent = name;
  $("#viewer").innerHTML = '<div class="spinner"></div>';
  $("#progress").hidden = true;
  $("#csvBtn").hidden = true;
  clearLog("Analysing…");
  const res = await fetch("/api/image", { method: "POST", body: rulesForm(fd) });
  const data = await res.json().catch(() => ({ error: "Server error" }));
  if (!res.ok || data.error) {
    clearLog();
    $("#viewer").innerHTML = `<div class="empty"><p>${esc(data.error || "Failed")}</p></div>`;
    return toast(data.error || "Failed");
  }
  $("#viewer").innerHTML = `<img src="${data.image}" alt="annotated result">`;
  $("#perf").textContent = `inference ${data.inference_ms} ms · total ${data.total_ms} ms`;
  const r = data.result;
  const nViol = r.persons.filter((p) => p.violations.length).length + r.garments.filter((g) => g.violations.length).length;
  setStats(r.persons.length, nViol, r.garments.length);
  clearLog(r.persons.length || r.garments.length ? "" : "Nothing detected.");
  r.garments.forEach((g, i) => {
    if (g.violations.length) addEvent({ kind: "SIZE_MISMATCH", title: `Garment ${i + 1}: ${g.violations[0]}`, detail: `chest ${g.chest_cm} cm`, time: "" });
    else addEvent({ kind: "GARMENT", title: `Garment ${i + 1}: size ${g.size}`, detail: g.chest_cm ? `chest ${g.chest_cm} cm · length ${g.length_cm} cm` : "no ruler in view", time: `conf ${g.conf.toFixed(2)}` });
  });
  r.persons.forEach((p, i) => {
    if (!p.violations.length) {
      addEvent({ kind: "OK", title: `Worker ${i + 1}: PPE OK`, detail: "helmet ✓ vest ✓", time: `conf ${p.conf.toFixed(2)}` });
      $("#log").firstElementChild.classList.add("ok");
    }
  });
  r.persons.forEach((p, i) =>
    p.violations.forEach((v) => addEvent({ kind: v, title: `Worker ${i + 1}: ${KIND[v]?.label || v}`, detail: p.in_zone && v !== "RESTRICTED_ZONE" ? "also inside restricted zone" : "", time: `conf ${p.conf.toFixed(2)}` }))
  );
}

// ---------------------------------------------------------------- video
async function runVideo(fd, name) {
  stopStream();
  $("#srcName").textContent = name;
  $("#viewer").innerHTML = '<div class="spinner"></div>';
  clearLog("Waiting for events…");
  setStats(0, 0, 0);
  const res = await fetch("/api/stream", { method: "POST", body: rulesForm(fd) });
  const data = await res.json().catch(() => ({ error: "Server error" }));
  if (!res.ok || data.error) return toast(data.error || "Failed to start stream");
  current = { sid: data.id, since: 0, poll: null };
  $("#viewer").innerHTML = `<img src="/stream/${data.id}.mjpg" alt="live annotated stream">`;
  $("#liveDot").hidden = false;
  $("#stopBtn").hidden = false;
  $("#progress").hidden = false;
  $("#csvBtn").hidden = false;
  $("#csvBtn").href = `/api/stream/${data.id}/events.csv`;
  const sid = data.id;
  current.poll = setInterval(async () => {
    if (current.sid !== sid) return;
    const r = await fetch(`/api/stream/${sid}/events?since=${current.since}`).then((x) => x.json()).catch(() => null);
    if (!r) return;
    r.events.forEach((e) => {
      current.since = Math.max(current.since, e.id);
      const who = e.track.replace("worker", "Worker").replace("garment", "Garment");
      addEvent({ kind: e.kind, title: `${who}: ${KIND[e.kind]?.label || e.kind}`, detail: e.detail, time: `t = ${e.time_s.toFixed(1)} s`, snap: e.snapshot });
    });
    const s = r.summary;
    const viol = Object.entries(s.by_kind).filter(([k]) => k !== "GARMENT").reduce((a, [, v]) => a + v, 0);
    setStats(s.workers_seen, viol, s.garments_seen);
    $("#perf").textContent = `${r.fps} FPS · frame ${r.pos}/${r.frames}`;
    $("#progress i").style.width = r.frames ? `${(100 * r.pos) / r.frames}%` : "0";
    if (r.done) {
      clearInterval(current.poll);
      $("#liveDot").hidden = true;
      $("#stopBtn").hidden = true;
      if (!r.events.length && !current.since) clearLog("No violations in this clip.");
    }
  }, 500);
}

// ---------------------------------------------------------------- wiring
function runSample(btn) {
  document.querySelectorAll(".thumb").forEach((b) => b.classList.toggle("active", b === btn));
  const fd = new FormData();
  fd.append("sample", btn.dataset.sample);
  (btn.dataset.kind === "video" ? runVideo : runImage)(fd, btn.dataset.sample);
}
document.querySelectorAll(".thumb").forEach((b) => b.addEventListener("click", () => runSample(b)));

function filterThumbs(group) {
  document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.filter === group));
  document.querySelectorAll(".thumb").forEach((t) => (t.hidden = t.dataset.group !== group));
}
document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => filterThumbs(b.dataset.filter)));
filterThumbs("floor");

function handleFile(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  document.querySelectorAll(".thumb").forEach((b) => b.classList.remove("active"));
  (file.type.startsWith("video") ? runVideo : runImage)(fd, file.name);
}
$("#fileInput").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
const up = document.querySelector(".upload");
["dragenter", "dragover"].forEach((ev) => up.addEventListener(ev, (e) => { e.preventDefault(); up.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => up.addEventListener(ev, (e) => { e.preventDefault(); up.classList.remove("over"); }));
up.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));

$("#conf").addEventListener("input", (e) => ($("#confVal").textContent = Number(e.target.value).toFixed(2)));
$("#stopBtn").addEventListener("click", stopStream);

fetch("/api/health").then((r) => r.json()).then((h) => {
  const chip = $("#modelChip");
  if (h.model?.error) { chip.textContent = "no model loaded"; chip.className = "chip err"; return; }
  const m = h.metrics;
  chip.textContent = `${h.model.weights} · ${h.model.backend}${m ? ` · mAP50 ${m.mAP50}` : ""}`;
  chip.className = "chip ok";
}).catch(() => {});
