// HydroFuse live node panel + 3-step demo.
// Polls /api/live once a second and renders: connection banner, live verdict,
// probe map, signal meters, charts, readout, the demo checklists and the
// "Live status" connection panel.
// Animations only touch transform/opacity (project dynamic-ui guardrail).

(() => {
  const POLL_MS = 1000;
  const $ = (id) => document.getElementById(id);
  let lastVerdict = null;
  let lastCase = null;

  const MODE_TEXT = {
    starting: ["Starting the serial bridge…", "Looking for the board."],
    no_board: ["No board found", "Plug the ESP32-S3 into USB. The bridge looks for Espressif devices every 2 s."],
    listening: ["Port open: waiting for the first reading…", "The node sends a reading every 2 seconds."],
    booting: ["Board is starting up…", "First reading arrives in about 2 seconds."],
    booted: ["Firmware running", "Waiting for the first full reading."],
    streaming: ["Live: streaming from the board", ""],
    download_mode: [
      "Board is in download (flashing) mode",
      "Press the RST / EN button on the ESP32-S3 once (not BOOT). It will restart into the HydroFuse firmware.",
    ],
    silent: [
      "Port is open but the board is silent",
      "Press RST / EN on the ESP32-S3 once. If it stays silent, re-flash with firmware\\build_flash.py.",
    ],
    disconnected: ["Board disconnected", "Reconnecting… check the USB cable."],
    error: ["Bridge error", ""],
    disabled: ["Hardware bridge is off", "Set hardware.enabled: true in config.yaml and restart the server."],
  };
  const WARN_MODES = new Set(["no_board", "download_mode", "silent", "disconnected", "error", "disabled"]);

  // ------------------------------------------------------------ banner
  function renderBanner(bridge) {
    const mode = bridge.mode || "starting";
    const [title, detail] = MODE_TEXT[mode] || [mode, ""];
    const banner = $("conn-banner");
    banner.dataset.mode = mode;
    banner.classList.toggle("warn", WARN_MODES.has(mode));
    $("conn-title").textContent = title;
    let extra = detail;
    if (mode === "streaming") {
      const fw = bridge.firmware_status || {};
      extra = `${fw.fw || "firmware"} · ${bridge.readings_received} readings · ${bridge.readings_stored} stored to the database`;
    } else if (bridge.last_error && (mode === "error" || mode === "disconnected")) {
      extra = `${detail} (${bridge.last_error})`;
    }
    $("conn-detail").textContent = extra;
    const ago = bridge.seconds_since_data;
    $("conn-meta").textContent = [bridge.port, ago != null ? `last data ${ago}s ago` : null].filter(Boolean).join(" · ");
    $("nav-live-dot").classList.toggle("on", mode === "streaming");
  }

  // ------------------------------------------------------------ verdict
  const VERDICT_WORD = { normal: "Normal", leak: "LEAK", rain: "Rain", watch: "Watch" };

  function renderVerdict(analysis, live) {
    const card = $("verdict-card");
    if (!analysis || !analysis.ready) {
      card.dataset.verdict = "none";
      $("verdict-word").textContent = live ? "Warming up" : "Waiting";
      $("verdict-headline").textContent = live ? "Collecting the first readings…" : "No readings from the board yet.";
      $("prob-fill").style.transform = "scaleX(0)";
      $("prob-value").textContent = "—";
      return;
    }
    const verdict = analysis.verdict;
    card.dataset.verdict = verdict;
    const word = $("verdict-word");
    word.textContent = VERDICT_WORD[verdict] || verdict;
    if (verdict !== lastVerdict) {
      word.classList.remove("bump");
      void word.offsetWidth; // restart the animation
      word.classList.add("bump");
      lastVerdict = verdict;
    }
    $("verdict-headline").textContent = analysis.headline;
    const p = analysis.leak_probability;
    $("prob-fill").style.transform = `scaleX(${p})`;
    $("prob-value").textContent = `${Math.round(p * 100)}%`;

    // Hero ring follows the live score while the board is streaming.
    if (typeof updateRiskRing === "function") updateRiskRing(p);
    const riskEl = $("stat-risk");
    if (riskEl) riskEl.textContent = `${Math.round(p * 100)}%`;
    $("ring-caption").textContent = "live risk";
  }

  // ------------------------------------------------------------ probes
  function renderProbes(analysis, latest) {
    const rise = analysis?.signals?.wet?.rise || [0, 0];
    const threshold = analysis?.signals?.wet?.threshold ?? 8;
    [0, 1].forEach((i) => {
      const g = $(`probe-${i + 1}`);
      const pct = latest?.moisture_pct?.[i];
      $(`probe-${i + 1}-value`).textContent = pct != null ? `${pct.toFixed(0)}% · raw ${latest.soil_raw[i]}` : "—";
      g.classList.toggle("wet", rise[i] >= threshold);
      g.classList.toggle("damp", rise[i] >= threshold / 2 && rise[i] < threshold);
    });
    $("vib-rings").classList.toggle("on", !!analysis?.signals?.vibration?.on);
  }

  // ------------------------------------------------------------ signal tiles
  function renderSignals(analysis) {
    ["wet", "vibration", "rain"].forEach((name) => {
      const tile = document.querySelector(`.signal-tile[data-signal="${name}"]`);
      const sig = analysis?.signals?.[name];
      if (!sig) return;
      tile.classList.toggle("on", sig.on);
      $(`sig-${name}-value`).textContent = Number(sig.value).toFixed(1);
      // Meter: threshold sits at 50% of the bar, so "past the mark" = triggered.
      const scale = Math.max(0, Math.min(1, sig.value / (sig.threshold * 2)));
      $(`sig-${name}-fill`).style.transform = `scaleX(${scale})`;
      let detail = sig.detail;
      if (name === "vibration") {
        detail += ` · ${sig.band_power_x_baseline}× quiet baseline`;
        if (sig.tone_injected) detail += " · tone injected (BOOT)";
      }
      if (name === "rain" && sig.on && sig.latched_s_left) detail += ` · remembered ${sig.latched_s_left}s more`;
      $(`sig-${name}-detail`).textContent = `${detail} · trigger ≥ ${sig.threshold}`;
    });
  }

  // ------------------------------------------------------------ charts (plain SVG)
  const W = 400, H = 140, PAD = 6;

  function scaleY(values, extra = []) {
    const all = values.concat(extra).filter((v) => v != null && !Number.isNaN(v));
    let min = Math.min(...all), max = Math.max(...all);
    if (!Number.isFinite(min)) { min = 0; max = 1; }
    if (max - min < 1e-6) { max += 1; min -= 1; }
    const span = max - min;
    return { min: min - span * 0.08, max: max + span * 0.08 };
  }
  function pathFor(values, t, ys) {
    const tMin = t[0], tMax = t[t.length - 1] || 1;
    const tx = (v) => ((v - tMin) / ((tMax - tMin) || 1)) * W;
    const ty = (v) => H - PAD - ((v - ys.min) / (ys.max - ys.min)) * (H - 2 * PAD);
    return values.map((v, i) => `${i ? "L" : "M"}${tx(t[i]).toFixed(1)},${ty(v).toFixed(1)}`).join(" ");
  }
  function gridLines() {
    return [0.25, 0.5, 0.75].map((f) => `<line class="grid-line" x1="0" x2="${W}" y1="${H * f}" y2="${H * f}" />`).join("");
  }
  function lineChart(svg, t, series, opts = {}) {
    if (!t || t.length < 2) { svg.innerHTML = gridLines(); return; }
    const ys = scaleY(series.flatMap((s) => s.values), opts.include || []);
    const ty = (v) => H - PAD - ((v - ys.min) / (ys.max - ys.min)) * (H - 2 * PAD);
    let html = gridLines();
    if (opts.toneMask) {
      const tMin = t[0], tMax = t[t.length - 1];
      opts.toneMask.forEach((on, i) => {
        if (!on || i === 0) return;
        const x0 = ((t[i - 1] - tMin) / (tMax - tMin)) * W, x1 = ((t[i] - tMin) / (tMax - tMin)) * W;
        html += `<rect class="tone-zone" x="${x0}" y="0" width="${Math.max(1, x1 - x0)}" height="${H}" />`;
      });
    }
    series.forEach((s) => {
      const d = pathFor(s.values, t, ys);
      if (s.area) html += `<path class="${s.area}" d="${d} L${W},${H} L0,${H} Z" />`;
      html += `<path class="line ${s.cls}" d="${d}" />`;
    });
    if (opts.threshold != null) {
      const y = ty(opts.threshold);
      html += `<line class="threshold" x1="0" x2="${W}" y1="${y}" y2="${y}" />`;
    }
    svg.innerHTML = html;
  }
  function spectrumChart(svg, spectrum) {
    if (!spectrum || !spectrum.length) { svg.innerHTML = gridLines(); return; }
    const max = Math.max(...spectrum, 1e-12);
    const bw = W / spectrum.length;
    let html = gridLines();
    // 25 bins of 10 Hz: the 40-80 Hz leak band is bins 4..7.
    html += `<rect class="band-zone" x="${4 * bw}" y="0" width="${4 * bw}" height="${H}" />`;
    spectrum.forEach((v, i) => {
      const h = Math.max(1.5, Math.sqrt(v / max) * (H - PAD * 2));
      const inBand = i >= 4 && i <= 7;
      html += `<rect class="bar${inBand ? " in-band" : ""}" x="${i * bw + 2}" y="${H - h}" width="${bw - 4}" height="${h}" rx="2" />`;
    });
    svg.innerHTML = html;
  }

  function renderCharts(series, latest, analysis) {
    if (!series || !series.t) return;
    lineChart($("chart-moisture"), series.t, [
      { values: series.moisture_1, cls: "line-pulse", area: "area-pulse" },
      { values: series.moisture_2, cls: "line-flux" },
    ]);
    lineChart($("chart-humidity"), series.t, [{ values: series.humidity, cls: "line-spark", area: "area-spark" }]);
    const bandThreshold = analysis?.signals?.vibration?.threshold;
    lineChart(
      $("chart-band"), series.t,
      [{ values: series.band_ratio, cls: "line-flux", area: "area-flux" }],
      { threshold: bandThreshold, include: bandThreshold != null ? [bandThreshold, 0] : [0], toneMask: series.tone }
    );
    spectrumChart($("chart-spectrum"), latest?.spectrum);
    const span = Math.round(-series.t[0]);
    $("legend-hum").textContent = `% RH · last ${span}s`;
    $("legend-band").textContent = `% of power · dashed = trigger`;
  }

  // ------------------------------------------------------------ readout + chips
  function renderReadout(latest, fw) {
    if (!latest) return;
    const items = [
      ["soil 1 raw", latest.soil_raw[0]],
      ["soil 2 raw", latest.soil_raw[1]],
      ["temperature", `${latest.temp_c.toFixed(1)} °C`],
      ["humidity", `${latest.humidity_pct.toFixed(0)} %`],
      ["pressure", `${latest.pressure_hpa.toFixed(1)} hPa`],
      ["vibration rms", `${(latest.vib_rms_g * 1000).toFixed(1)} mg`],
      ["peak freq", `${latest.dominant_freq_hz.toFixed(0)} Hz`],
      ["magnetic field", `${latest.mag_ut.toFixed(1)} µT`],
    ];
    $("readout-grid").innerHTML = items.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");

    const sensors = fw?.sensors || {};
    const chips = Object.entries(sensors).map(([k, v]) => {
      const sim = String(v).includes("simulated") || String(v).includes("internal") || String(v).includes("no-signal");
      return `<span class="chip ${sim ? "sim" : "real"}" title="${sim ? "not detected: simulated or fallback" : "real sensor"}">${k}: ${v}</span>`;
    });
    if (fw?.i2c_bus === "stuck_low") {
      chips.push(`<span class="chip sim" title="SDA/SCL read LOW at boot: usually a sensor board without VCC, or SDA/SCL wired to GND">I2C bus stuck low: check HW-290 / BME280 power wiring</span>`);
    } else if (fw?.i2c) {
      chips.push(`<span class="chip">I2C: ${fw.i2c.join(" ") || "none"}</span>`);
    }
    if (latest.tone_injected) chips.push(`<span class="chip tone">60 Hz tone injected (BOOT)</span>`);
    if (!latest.bme_ok && !latest.dht_ok) chips.push(`<span class="chip sim">No humidity sensor answering (BME280 / DHT11)</span>`);
    const humLabel = document.getElementById("hum-sensor");
    if (humLabel) humLabel.textContent = latest.bme_ok ? "BME280" : (latest.dht_ok ? "DHT11" : "simulated");
    $("sensor-chips").innerHTML = chips.join("");
  }

  // ------------------------------------------------------------ demo
  function renderDemo(analysis) {
    const demo = analysis?.demo || null;
    const signals = analysis?.signals || {};
    document.querySelectorAll(".demo-card").forEach((card) => {
      const active = demo && demo.case === card.dataset.case;
      card.classList.toggle("active", !!active);
      card.classList.toggle("matched", !!(active && demo.matched_once));
      if (!card.querySelector(".demo-stamp")) {
        const stamp = document.createElement("span");
        stamp.className = "demo-stamp";
        stamp.textContent = "✓ DETECTED";
        card.appendChild(stamp);
      }
      card.querySelectorAll(".demo-expect li").forEach((li) => {
        const sig = signals[li.dataset.sig];
        const ok = active && sig && (li.dataset.want === "on" ? sig.on : !sig.on);
        li.classList.toggle("ok", !!ok);
      });
      const btn = card.querySelector(".demo-start");
      btn.textContent = active ? "Restart step" : `Start step ${card.querySelector(".demo-num").textContent.replace(/^0/, "")}`;
    });

    const bar = $("demo-bar");
    bar.classList.toggle("running", !!demo);
    if (!demo) {
      $("demo-bar-text").textContent = "No step running. Press Start on a step.";
    } else {
      const now = VERDICT_WORD[analysis.verdict] || analysis.verdict;
      const status = demo.matched
        ? `✓ verdict is ${now}, as expected`
        : demo.matched_once ? `was detected; now ${now}` : `verdict ${now}, waiting for ${VERDICT_WORD[demo.expect]}`;
      $("demo-bar-text").textContent = `Step: ${demo.title} · ${demo.elapsed_s.toFixed(0)}s · ${status}`;
    }
    if (demo?.case !== lastCase) lastCase = demo?.case ?? null;
  }

  async function startDemo(caseName) {
    try {
      const res = await fetch(`/api/demo/${caseName}`, { method: "POST" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        $("demo-bar-text").textContent = `Couldn't start: ${body.detail || res.status}`;
      }
      poll();
    } catch (err) {
      $("demo-bar-text").textContent = "Couldn't reach the server.";
    }
  }

  function initDemoControls() {
    document.querySelectorAll(".demo-start").forEach((btn) =>
      btn.addEventListener("click", () => startDemo(btn.dataset.case))
    );
    $("demo-stop").addEventListener("click", () => startDemo("stop"));
    // magnetic tilt, same feel as the node cards
    document.querySelectorAll(".demo-card").forEach((card) => {
      card.addEventListener("mousemove", (e) => {
        const r = card.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width - 0.5, py = (e.clientY - r.top) / r.height - 0.5;
        card.style.transform = `perspective(700px) rotateX(${(-py * 4).toFixed(2)}deg) rotateY(${(px * 4).toFixed(2)}deg)`;
      });
      card.addEventListener("mouseleave", () => (card.style.transform = ""));
    });
  }

  // ------------------------------------------------------------ live connection status
  // One row per physical connection on the node. Pins come from the firmware's
  // STATUS line (firmware 1.4+), so the panel always shows the wiring the board
  // is actually using; the defaults below are only for older firmware.
  const DEFAULT_PINS = { sda: 8, scl: 9, dht: 41, soil1: 15, soil2: 7 };
  const SOIL_NO_SIGNAL = 60;
  const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const wiring = (...parts) => parts.map((p) => `<span>${esc(p)}</span>`).join("");
  const fmt = (v, d = 1, unit = "") => (typeof v === "number" && isFinite(v) ? `${v.toFixed(d)}${unit}` : "–");

  function connectionRows(data) {
    const bridge = data.bridge || {};
    const fw = bridge.firmware_status || {};
    const s = fw.sensors || {};
    const latest = data.latest || null;
    const pins = { ...DEFAULT_PINS, ...(fw.pins || {}) };
    const i2c = fw.i2c || [];
    const streaming = bridge.mode === "streaming" && latest;
    const rows = [];
    const add = (part, sub, wire, state, label, value, hint = "") =>
      rows.push({ part, sub, wire, state, label, value, hint });

    // USB link
    const usbState = { streaming: "ok", listening: "warn", booting: "warn", booted: "warn", starting: "warn", disabled: "off" }[bridge.mode] || "bad";
    const ago = bridge.seconds_since_data;
    add("ESP32-S3 board", fw.fw || "firmware ?", wiring(`USB → ${bridge.port || "?"}`), usbState,
      (bridge.mode || "unknown").replace("_", " "),
      `${bridge.readings_received ?? 0} readings${typeof ago === "number" ? ` · last ${ago.toFixed(0)} s ago` : ""}`,
      usbState === "bad" || usbState === "off" ? (MODE_TEXT[bridge.mode] || [])[1] || "" : "");

    if (!streaming) {
      return { rows, live: false };
    }

    // Soil probes
    [["soil1", 0, "Soil probe 1", "node_01"], ["soil2", 1, "Soil probe 2", "node_02"]].forEach(([key, i, name, node]) => {
      const raw = latest.soil_raw?.[i];
      const noSignal = String(s[key] || "").startsWith("no-signal") || (typeof raw === "number" && raw < SOIL_NO_SIGNAL);
      add(name, `capacitive · ${node}`, wiring("VCC → 3V3", "GND → GND", `AO → GPIO${pins[key]}`),
        noSignal ? "bad" : "ok", noSignal ? "no signal (0 V)" : "reading",
        `raw ${raw ?? "–"} · ${fmt(latest.moisture_pct?.[i], 0, " % wet")}`,
        noSignal ? "A powered probe gives ~1 V in water, ~2.5 V in air, never 0. Check its VCC and GND wires." : "");
    });

    // DHT11
    const dhtOk = !!latest.dht_ok;
    add("DHT11", "humidity + temperature", wiring("VCC → 3V3", "GND → GND", `DATA → GPIO${pins.dht}`),
      dhtOk ? "ok" : (latest.bme_ok ? "off" : "bad"), dhtOk ? "answering" : (latest.bme_ok ? "not used (BME280 active)" : "not answering"),
      dhtOk && s.humidity === "dht11" ? `${fmt(latest.humidity_pct, 0, " % RH")}` : "–",
      dhtOk || latest.bme_ok ? "" : "Check VCC, GND and DATA. A bare 4-pin DHT11 also needs 10 kΩ from DATA to 3V3.");

    // I2C bus
    const busStuck = fw.i2c_bus === "stuck_low";
    add("I2C bus", "shared by HW-290 + BME280", wiring(`SDA → GPIO${pins.sda}`, `SCL → GPIO${pins.scl}`),
      busStuck ? "bad" : (i2c.length ? "ok" : "warn"),
      busStuck ? "stuck low" : (i2c.length ? `${i2c.length} device(s)` : "no devices"),
      i2c.length ? i2c.join(" ") : "–",
      busStuck ? "SDA/SCL are held at 0 V: a sensor board without VCC, or SDA/SCL touching GND."
        : (i2c.length ? "" : "Bus is free but nothing answers: check VCC/GND to the HW-290 and BME280."));

    // HW-290 parts
    const mpu = s.accel === "mpu6050";
    add("MPU6050", "HW-290 · vibration", wiring("VCC_IN → 3V3", "GND → GND", "on I2C (0x68)"),
      mpu ? "ok" : "bad", mpu ? "found" : "not found", mpu ? `${fmt((latest.vib_rms_g ?? NaN) * 1000, 1, " mg rms")} · peak ${fmt(latest.dominant_freq_hz, 0, " Hz")}` : "simulated");
    const mag = s.mag === "hmc5883l" || s.mag === "qmc5883l";
    add("Magnetometer", `HW-290 · ${mag ? s.mag.toUpperCase() : "QMC5883L / HMC5883L"}`, wiring("via MPU6050 bypass", "0x0D / 0x1E"),
      mag ? "ok" : "bad", mag ? "found" : "not found", mag ? fmt(latest.mag_ut, 1, " µT") : "simulated");
    const bmp = s.pressure === "bmp180" || (latest.bme_ok && i2c.includes("0x77"));
    add("BMP180", "HW-290 · pressure", wiring("on I2C (0x77)"),
      bmp ? "ok" : (latest.bme_ok ? "off" : "bad"), bmp ? "found" : (latest.bme_ok ? "not needed (BME280)" : "not found"),
      s.pressure === "bmp180" ? fmt(latest.pressure_hpa, 1, " hPa") : "–");

    // BME280
    const bme = !!latest.bme_ok;
    add("BME280", "temp + humidity + pressure", wiring("VIN → 3V3", "GND → GND", `SDA → GPIO${pins.sda}`, `SCL → GPIO${pins.scl}`, "SDO → GND (0x76)"),
      bme ? "ok" : "bad", bme ? "found" : "not found",
      bme ? `${fmt(latest.temp_c, 1, " °C")} · ${fmt(latest.humidity_pct, 0, " % RH")} · ${fmt(latest.pressure_hpa, 1, " hPa")}` : "–");

    return { rows, live: true };
  }

  function diagnose(data, rows, live) {
    const bridge = data.bridge || {};
    if (!live) {
      const [title, hint] = MODE_TEXT[bridge.mode] || ["Waiting for the board", ""];
      return { state: bridge.mode === "disabled" ? "warn" : "bad", html: `<b>${esc(title)}.</b> ${esc(hint)}` };
    }
    const by = Object.fromEntries(rows.map((r) => [r.part, r]));
    const probesDead = by["Soil probe 1"].state === "bad" && by["Soil probe 2"].state === "bad";
    const i2cDead = by["I2C bus"].state !== "ok";
    const dhtDead = by["DHT11"].state === "bad";
    if (probesDead && i2cDead && dhtDead) {
      return { state: "bad", html: "<b>No sensor is getting power.</b> Both probes read 0 V, no I2C device answers and the DHT11 is silent. "
        + "When everything is dead at once it is the shared supply: check the jumper from the ESP32-S3 <b>3V3</b> pin to the breadboard <b>+</b> rail and from <b>GND</b> to the <b>−</b> rail (long breadboards often split the rail in the middle). A multimeter across any sensor's VCC–GND should read 3.3 V." };
    }
    const bad = rows.filter((r) => r.state === "bad");
    if (bad.length) {
      return { state: "warn", html: `<b>${bad.length} connection${bad.length > 1 ? "s" : ""} need attention:</b> ${bad.map((r) => esc(r.part)).join(", ")}. See the hint under each one.` };
    }
    return { state: "ok", html: "<b>All connected parts are reporting.</b>" };
  }

  function renderConnections(data) {
    const { rows, live } = connectionRows(data);
    const diag = diagnose(data, rows, live);
    const issues = rows.filter((r) => r.state === "bad").length;

    const dot = $("conn-open-dot");
    if (dot) dot.className = `conn-open-dot ${diag.state}`;
    const badge = $("conn-badge");
    if (badge) {
      badge.hidden = issues === 0;
      badge.textContent = `${issues} issue${issues === 1 ? "" : "s"}`;
    }

    const overlay = $("conn-overlay");
    if (!overlay || overlay.hidden) return;   // only redraw the table while it is open
    $("conn-diagnosis").className = `conn-diagnosis ${diag.state}`;
    $("conn-diagnosis").innerHTML = diag.html;
    $("conn-updated").textContent = `updated ${new Date().toLocaleTimeString()} · ${rows.length} connections`;
    $("conn-rows").innerHTML = rows.map((r) => `
      <tr>
        <td class="conn-part">${esc(r.part)}<small>${esc(r.sub)}</small></td>
        <td class="conn-wiring">${r.wire}</td>
        <td><span class="conn-st ${r.state}">${esc(r.label)}</span>${r.hint ? `<span class="conn-hint">${esc(r.hint)}</span>` : ""}</td>
        <td class="conn-value">${esc(r.value)}</td>
      </tr>`).join("");
  }

  let lastLiveData = null;
  function initConnectionPanel() {
    const overlay = $("conn-overlay");
    const open = () => { overlay.hidden = false; if (lastLiveData) renderConnections(lastLiveData); $("conn-close").focus(); };
    const close = () => { overlay.hidden = true; };
    $("conn-open")?.addEventListener("click", open);
    $("conn-close")?.addEventListener("click", close);
    overlay?.addEventListener("click", (e) => { if (e.target === overlay) close(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !overlay.hidden) close(); });
  }

  // ------------------------------------------------------------ loop
  let polling = false;
  async function poll() {
    if (polling) return;
    polling = true;
    try {
      const res = await fetch("/api/live", { cache: "no-store" });
      const data = await res.json();
      const bridge = data.bridge || {};
      const live = bridge.mode === "streaming";
      window.hydrofuseLive = live && data.analysis?.ready;
      renderBanner(bridge);
      renderVerdict(data.analysis, live);
      renderProbes(data.analysis, data.latest);
      renderSignals(data.analysis);
      renderCharts(data.series, data.latest, data.analysis);
      renderReadout(data.latest, bridge.firmware_status);
      renderDemo(data.analysis);
      lastLiveData = data;
      renderConnections(data);
    } catch (err) {
      renderBanner({ mode: "error", last_error: "server unreachable" });
      lastLiveData = { bridge: { mode: "error" } };
      renderConnections(lastLiveData);
    } finally {
      polling = false;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    initDemoControls();
    initConnectionPanel();
    poll();
    setInterval(poll, POLL_MS);
  });
})();
