const $ = (selector) => document.querySelector(selector);
const percent = new Intl.NumberFormat("tr-TR", { style: "percent", maximumFractionDigits: 1 });
const integer = new Intl.NumberFormat("tr-TR");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const state = { classes: [], pixels: null, channel: "rgb", request: 0, seed: 0, metrics: null };

function element(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `Sunucu ${response.status} hatası döndürdü.`);
  }
  return response.json();
}

function notify(message) {
  $("#notice").textContent = message || "";
  $("#notice").hidden = !message;
}

/* Numune: 32×32 ızgara */

const canvas = $("#pixels");
const ctx = canvas.getContext("2d");
const CELL = canvas.width / 32;
let reveal = 0;

function pixelColor(index) {
  const [r, g, b] = state.pixels.slice(index * 3, index * 3 + 3);
  if (state.channel === "0") return `rgb(${r} 0 0)`;
  if (state.channel === "1") return `rgb(0 ${g} 0)`;
  if (state.channel === "2") return `rgb(0 0 ${b})`;
  return `rgb(${r} ${g} ${b})`;
}

function drawPixels(rows = 32) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (let i = 0; i < 1024; i++) {
    const x = i % 32;
    const y = Math.floor(i / 32);
    if (state.pixels && y < rows) ctx.fillStyle = pixelColor(i);
    else if (!state.pixels) ctx.fillStyle = (x + y) % 2 ? "#151515" : "#1f1f1f";
    else continue;
    ctx.fillRect(x * CELL, y * CELL, CELL - 1, CELL - 1);
  }
}

// Yeni görüntü satır satır taranarak gelir.
function scanIn() {
  cancelAnimationFrame(reveal);
  if (reducedMotion.matches || document.hidden) return drawPixels();
  const start = performance.now();
  const step = (now) => {
    const rows = Math.min(32, Math.ceil(((now - start) / 420) * 32));
    drawPixels(rows);
    if (rows < 32) reveal = requestAnimationFrame(step);
  };
  reveal = requestAnimationFrame(step);
}

const IDLE_READOUT = $("#readout").textContent;

canvas.addEventListener("pointermove", (event) => {
  if (!state.pixels) return;
  const box = canvas.getBoundingClientRect();
  const x = Math.min(31, Math.max(0, Math.floor(((event.clientX - box.left) / box.width) * 32)));
  const y = Math.min(31, Math.max(0, Math.floor(((event.clientY - box.top) / box.height) * 32)));
  const [r, g, b] = state.pixels.slice((y * 32 + x) * 3, (y * 32 + x) * 3 + 3);
  $("#readout").textContent = `Sütun ${x + 1}, satır ${y + 1}. Kırmızı ${r}, yeşil ${g}, mavi ${b}.`;
});
canvas.addEventListener("pointerleave", () => { $("#readout").textContent = IDLE_READOUT; });

document.querySelectorAll("[data-channel]").forEach((button) => {
  button.addEventListener("click", () => {
    state.channel = button.dataset.channel;
    document.querySelectorAll("[data-channel]").forEach((other) =>
      other.setAttribute("aria-pressed", other === button));
    cancelAnimationFrame(reveal);
    drawPixels();
  });
});

/* Karar */

function showVerdict(result, source) {
  const ranked = result.probabilities
    .map((p, i) => ({ p, name: state.classes[i], index: i }))
    .sort((a, b) => b.p - a.p);
  const top = ranked[0];

  state.pixels = result.pixels;
  scanIn();

  $("#source").textContent = source;
  $("#guess").textContent = top.name;
  $("#confidence").textContent = `${percent.format(top.p)} olasılıkla`;

  const caveat = $("#caveat");
  caveat.hidden = top.p >= 0.6;
  caveat.textContent = "Ağ kararsız. Yalnızca on sınıfı tanıyor; bu görüntü onlardan biri olmayabilir.";

  $("#scores").replaceChildren(...ranked.map(({ p, name }) => {
    const fill = element("span", { className: "fill" });
    fill.style.width = `${p * 100}%`;
    return element("li", {},
      element("span", { textContent: name }),
      element("span", { className: "track" }, fill),
      element("span", { textContent: percent.format(p) }));
  }));

  showBlocks(result.blocks);
}

function showBlocks(blocks) {
  const names = ["Birinci blok", "İkinci blok", "Üçüncü blok"];
  $("#blocks").replaceChildren(...blocks.map((block, i) => {
    const maps = element("div", { className: "maps" }, ...block.maps.map((map) => {
      const view = element("canvas", { width: block.size, height: block.size, title: `Kanal ${map.channel + 1}` });
      const context = view.getContext("2d");
      const image = context.createImageData(block.size, block.size);
      map.values.forEach((v, n) => {
        const t = v / 255;
        // Kağıt beyazından sinyal mavisine tek renkli rampa.
        image.data.set([244 - 208 * t, 244 - 190 * t, 244 - 20 * t, 255], n * 4);
      });
      context.putImageData(image, 0, 0);
      return view;
    }));
    return element("div", { className: "block" },
      element("div", {},
        element("h3", { textContent: names[i] }),
        element("p", { textContent: `${block.channels} kanal, her biri ${block.size}×${block.size}` })),
      maps);
  }));
  $("#inside").hidden = false;
}

// Art arda tıklamalarda yalnızca son isteğin yanıtı ekrana yazılır.
async function classify(load, source) {
  const request = ++state.request;
  $("#source").textContent = "Sınıflandırılıyor…";
  try {
    const result = await load();
    if (request !== state.request) return;
    notify("");
    showVerdict(result, source(result));
  } catch (error) {
    if (request !== state.request) return;
    notify(error.message);
    $("#source").textContent = "Tahmin yapılamadı.";
  }
}

function classifySample(id) {
  markThumb(id);
  return classify(
    () => api(`/api/tahmin/ornek/${id}`),
    (result) => {
      const correct = result.probabilities.indexOf(Math.max(...result.probabilities)) === result.label;
      return `Test görüntüsü ${id}. Gerçek etiket ${state.classes[result.label]}, tahmin ${correct ? "doğru" : "yanlış"}.`;
    });
}

function classifyFile(file) {
  if (!file) return;
  location.hash = "siniflandir";
  markThumb(null);
  const body = new FormData();
  body.append("file", file);
  classify(() => api("/api/tahmin", { method: "POST", body }), () => `Yüklediğin dosya: ${file.name}`);
}

/* Örnekler ve yükleme */

function markThumb(id) {
  document.querySelectorAll("#thumbs button").forEach((button) =>
    button.setAttribute("aria-pressed", Number(button.dataset.id) === id));
}

async function loadSamples() {
  const samples = await api(`/api/ornekler?seed=${state.seed}`);
  $("#thumbs").replaceChildren(...samples.map(({ id, label }) => {
    const button = element("button", { type: "button", title: `Gerçek etiket: ${state.classes[label]}` },
      element("img", { src: `/api/gorsel/${id}.png`, alt: `${state.classes[label]} örneği` }));
    button.dataset.id = id;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => classifySample(id));
    return element("li", {}, button);
  }));
  return samples;
}

$("#shuffle").addEventListener("click", () => {
  state.seed += 1;
  loadSamples().catch((error) => notify(error.message));
});
$("#file").addEventListener("change", (event) => {
  classifyFile(event.target.files[0]);
  event.target.value = "";
});

const stage = $("#stage");
addEventListener("dragover", (event) => {
  event.preventDefault();
  stage.classList.add("dragging");
});
addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) stage.classList.remove("dragging");
});
addEventListener("drop", (event) => {
  event.preventDefault();
  stage.classList.remove("dragging");
  classifyFile(event.dataTransfer.files[0]);
});
addEventListener("paste", (event) => classifyFile(event.clipboardData.files[0]));

/* Değerlendirme */

const tooltip = $("#tooltip");
function showTooltip(text, x, y) {
  tooltip.textContent = text;
  tooltip.hidden = false;
  tooltip.style.left = `${Math.min(x + 14, innerWidth - tooltip.offsetWidth - 8)}px`;
  tooltip.style.top = `${y + 14}px`;
}
const hideTooltip = () => { tooltip.hidden = true; };

function showCell(truth, guess) {
  const { confusion, examples } = state.metrics;
  const count = confusion[truth][guess];
  const total = confusion[truth].reduce((a, b) => a + b, 0);
  const names = state.classes;

  document.querySelectorAll("#matrix button").forEach((button) =>
    button.setAttribute("aria-pressed", button.dataset.key === `${truth}-${guess}`));
  $("#cell-title").textContent = truth === guess ? `${names[truth]}: doğru bilinenler` : `${names[guess]} sanılan: ${names[truth]}`;
  $("#cell-note").textContent = count
    ? `Gerçekte “${names[truth]}” olan ${integer.format(total)} görüntünün ${integer.format(count)} tanesine “${names[guess]}” dendi. Aşağıda ağın en emin oldukları var.`
    : "Bu hücrede hiç görüntü yok.";

  $("#mistakes").replaceChildren(...(examples[`${truth}-${guess}`] || []).map(([id, confidence]) => {
    const button = element("button", { type: "button", title: "Sınıflandırma ekranında aç" },
      element("img", { src: `/api/gorsel/${id}.png`, alt: `Test görüntüsü ${id}` }),
      percent.format(confidence));
    button.addEventListener("click", () => {
      location.hash = "siniflandir";
      classifySample(id);
      scrollTo({ top: 0 });
    });
    return element("li", {}, button);
  }));
}

function drawMatrix() {
  const { confusion } = state.metrics;
  const names = state.classes;
  const head = element("tr", {}, element("td"), ...names.map((name) => element("th", { scope: "col", textContent: name })));

  const rows = confusion.map((row, truth) => {
    const total = row.reduce((a, b) => a + b, 0);
    return element("tr", {}, element("th", { scope: "row", textContent: names[truth] }), ...row.map((count, guess) => {
      const strength = Math.sqrt(count / total);
      const label = `Gerçek ${names[truth]}, tahmin ${names[guess]}: ${count}`;
      const button = element("button", { type: "button", textContent: count, ariaLabel: label });
      button.dataset.key = `${truth}-${guess}`;
      button.style.background = `color-mix(in oklab, var(--signal) ${Math.round(strength * 100)}%, var(--paper))`;
      button.style.color = strength > 0.45 ? "#fff" : "#000";
      button.addEventListener("click", () => showCell(truth, guess));
      button.addEventListener("pointermove", (e) => showTooltip(`${label}\n${percent.format(count / total)}`, e.clientX, e.clientY));
      button.addEventListener("pointerleave", hideTooltip);
      return element("td", {}, button);
    }));
  });
  $("#matrix").replaceChildren(element("thead", {}, head), element("tbody", {}, ...rows));

  // Açılışta en sık yapılan hata seçili gelir.
  let worst = [0, 1];
  confusion.forEach((row, t) => row.forEach((count, g) => {
    if (t !== g && count > confusion[worst[0]][worst[1]]) worst = [t, g];
  }));
  showCell(...worst);
}

function table(target, headings, rows) {
  $(target).replaceChildren(
    element("thead", {}, element("tr", {}, ...headings.map((h) => element("th", { scope: "col", textContent: h })))),
    element("tbody", {}, ...rows.map((cells) => element("tr", {}, ...cells.map((c) => element("td", {}, c))))));
}

function drawReport() {
  const rows = state.metrics.per_class.map((row, i) => {
    const bar = element("i");
    bar.style.width = `${row.f1 * 100}%`;
    return [
      state.classes[i],
      percent.format(row.precision),
      percent.format(row.recall),
      element("span", {}, element("span", { className: "meter" }, bar), percent.format(row.f1)),
    ];
  });
  table("#report", ["Sınıf", "Kesinlik", "Duyarlılık", "F1"], rows);
}

function lineChart(target, series, format, domain) {
  const W = 560, H = 260, left = 52, right = 12, top = 10, bottom = 28;
  const count = series[0].values.length;
  const [min, max] = domain;
  const x = (i) => left + (count === 1 ? 0.5 : i / (count - 1)) * (W - left - right);
  const y = (v) => top + (1 - (v - min) / (max - min)) * (H - top - bottom);

  const node = (name, attrs, text) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [key, value] of Object.entries(attrs)) n.setAttribute(key, value);
    if (text !== undefined) n.textContent = text;
    return n;
  };
  const svg = node("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": series.map((s) => s.name).join(" ve ") });

  for (let i = 0; i <= 4; i++) {
    const value = min + ((max - min) * i) / 4;
    svg.append(node("line", { x1: left, x2: W - right, y1: y(value), y2: y(value), stroke: "#d4d4d4" }));
    svg.append(node("text", { x: left - 8, y: y(value) + 4, "text-anchor": "end" }, format(value)));
  }
  [...new Set([0, Math.floor((count - 1) / 2), count - 1])].forEach((i) =>
    svg.append(node("text", { x: x(i), y: H - 8, "text-anchor": i && i === count - 1 ? "end" : "middle" }, `${i + 1}. tur`)));

  series.forEach((s) => {
    svg.append(node("polyline", {
      points: s.values.map((v, i) => `${x(i)},${y(v)}`).join(" "),
      fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round",
    }));
    if (count === 1) svg.append(node("circle", { cx: x(0), cy: y(s.values[0]), r: 4, fill: s.color }));
  });

  const cursor = node("line", { y1: top, y2: H - bottom, stroke: "#000", visibility: "hidden" });
  svg.append(cursor);
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const position = ((event.clientX - box.left) / box.width) * W;
    const i = Math.round(Math.min(1, Math.max(0, (position - left) / (W - left - right))) * (count - 1));
    cursor.setAttribute("x1", x(i));
    cursor.setAttribute("x2", x(i));
    cursor.setAttribute("visibility", "visible");
    showTooltip([`${i + 1}. tur`, ...series.map((s) => `${s.name}: ${format(s.values[i])}`)].join("\n"), event.clientX, event.clientY);
  });
  svg.addEventListener("pointerleave", () => { cursor.setAttribute("visibility", "hidden"); hideTooltip(); });
  $(target).replaceChildren(svg);
}

function drawTraining() {
  const { history, training, parameters } = state.metrics;
  $("#training-note").textContent =
    `${integer.format(parameters)} parametreli ağ, ${integer.format(training.train_size)} görüntüyle ${training.epochs} tur eğitildi (${integer.format(training.minutes)} dakika, yığın boyutu ${training.batch_size}).`;

  const pair = (train, val) => [
    { name: "Eğitim", values: history[train], color: "#2436e0" },
    { name: "Doğrulama", values: history[val], color: "#c2480a" },
  ];
  const decimal = (v) => v.toLocaleString("tr-TR", { maximumFractionDigits: 2 });
  lineChart("#chart-accuracy", pair("accuracy", "val_accuracy"), (v) => percent.format(v), [0, 1]);
  lineChart("#chart-loss", pair("loss", "val_loss"), decimal,
    [0, Math.ceil(Math.max(...history.loss, ...history.val_loss))]);

  table("#history", ["Tur", "Eğitim doğruluğu", "Doğrulama doğruluğu", "Eğitim kaybı", "Doğrulama kaybı"],
    history.accuracy.map((_, i) => [
      i + 1,
      percent.format(history.accuracy[i]), percent.format(history.val_accuracy[i]),
      decimal(history.loss[i]), decimal(history.val_loss[i]),
    ]));
}

async function loadEvaluation() {
  try {
    state.metrics = await api("/api/metrikler");
    const { accuracy, test_size: size, training } = state.metrics;
    $("#accuracy").textContent = percent.format(accuracy);
    $("#accuracy-note").textContent =
      `Eğitimde hiç kullanılmayan ${integer.format(size)} test görüntüsünde doğru tahmin oranı. Model ${new Date(training.date).toLocaleDateString("tr-TR", { day: "numeric", month: "long", year: "numeric" })} tarihinde eğitildi.`;
    drawMatrix();
    drawReport();
    drawTraining();
    notify("");
  } catch (error) {
    notify(error.message);
  }
}

/* Görünümler */

function route() {
  const view = location.hash === "#degerlendirme" ? "degerlendirme" : "siniflandir";
  ["siniflandir", "degerlendirme"].forEach((name) => { $(`#view-${name}`).hidden = name !== view; });
  document.querySelectorAll("nav a").forEach((link) => {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  hideTooltip();
  if (view === "degerlendirme" && !state.metrics && state.classes.length) loadEvaluation();
}
addEventListener("hashchange", route);

async function start() {
  drawPixels();
  route();
  try {
    state.classes = await api("/api/siniflar");
    route();
    const samples = await loadSamples();
    if (!state.request) classifySample(samples[0].id);
  } catch (error) {
    notify(error.message);
  }
}
start();
