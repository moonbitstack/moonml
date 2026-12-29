/* Interactive decision-surface demo. Runs live in the browser via MoonBit compiled to JavaScript. */

const engineUrl = new URL("../engine/moonml.js", import.meta.url);
let enginePromise = null;

function loadEngine() {
  if (!enginePromise) {
    enginePromise = import(engineUrl.href).catch((err) => {
      enginePromise = null;
      throw err;
    });
  }
  return enginePromise;
}

const ALGO_NOTES = {
  ridge: "Ridge regression fits a linear score on the 0/1 labels with an L2 penalty; the plane is shaded by the clipped prediction around 0.5.",
  logistic: "Logistic regression fits a linear log-odds boundary by Newton-Raphson; shading follows the predicted probability of class 1.",
  forest: "A random forest of CART regression trees averages its 0/1 label predictions; shading crosses 0.5 at the ensemble boundary.",
  gbdt: "Shallow gradient-boosted trees fit the 0/1 labels in sequence; shading follows the boosted score around 0.5.",
  knn: "k-nearest-neighbour classification on a Flat L2 index; the plane shows the majority vote of the k nearest samples.",
  kmeans: "KMeans ignores labels and partitions the plane by nearest centroid; shading marks the assigned cluster.",
};

const PARAM_TITLES = {
  ridge: "Regularization",
  logistic: "Regularization",
  forest: "Ensemble",
  gbdt: "Boosting",
  knn: "Neighborhood",
  kmeans: "Clustering",
};

function parseHex(value) {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec((value || "").trim());
  if (!m) return [128, 128, 128];
  let h = m[1];
  if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}
const mix = (a, b, k) => {
  const u = Math.max(0, Math.min(1, k));
  return [
    Math.round(a[0] + (b[0] - a[0]) * u),
    Math.round(a[1] + (b[1] - a[1]) * u),
    Math.round(a[2] + (b[2] - a[2]) * u),
  ];
};
const rgba = (c, a) => "rgba(" + c[0] + "," + c[1] + "," + c[2] + "," + a + ")";

function mount(root) {
  const canvas = root.querySelector("[data-demo-canvas]");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const algoButtons = Array.from(root.querySelectorAll("[data-algo]"));
  const classButtons = Array.from(root.querySelectorAll("[data-class]"));
  const datasetButtons = Array.from(root.querySelectorAll("[data-dataset]"));
  const kInput = root.querySelector("[data-demo-k]");
  const kOut = root.querySelector("[data-demo-k-out]");
  const paramInputs = Array.from(root.querySelectorAll("[data-param]"));
  const paramGroups = Array.from(root.querySelectorAll("[data-param-group]"));
  const paramTitle = root.querySelector("[data-param-title]");
  const wide = root.classList.contains("demo--wide") || !!root.querySelector(".demo--wide");
  const paletteSource = root.querySelector(".demo") || root;

  const state = {
    engine: null,
    points: [],
    algo: root.dataset.initialAlgo || "logistic",
    cls: 0,
    k: 5,
    params: {
      alpha: 0.25,
      c: 8,
      forest_trees: 12,
      forest_depth: 4,
      gbdt_trees: 24,
      gbdt_depth: 2,
      kmeans_k: 2,
    },
    dataset: root.dataset.initialDataset || "clusters",
    result: null,
    error: "",
    timer: 0,
  };

  const palette = () => {
    const cs = getComputedStyle(paletteSource);
    const read = (name, fallback) => {
      const v = cs.getPropertyValue(name);
      return (v && v.trim()) || fallback;
    };
    return {
      bg: parseHex(read("--plot-bg", "#f1f5fa")),
      c0: parseHex(read("--plot-c0", "#dbe6fb")),
      c1: parseHex(read("--plot-c1", "#d0eee9")),
      ink: parseHex(read("--plot-ink", "#121826")),
    };
  };

  const setStatus = (text, kind) => {
    const box = root.querySelector("[data-demo-status]") || document.querySelector("[data-demo-status]");
    if (!box) return;
    box.textContent = text || "";
    if (kind) box.dataset.state = kind;
    else delete box.dataset.state;
  };

  const syncButtons = () => {
    algoButtons.forEach((b) => {
      const on = b.dataset.algo === state.algo;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    classButtons.forEach((b) => {
      const on = Number(b.dataset.class) === state.cls;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", String(on));
    });
    datasetButtons.forEach((b) => {
      const on = b.dataset.dataset === state.dataset;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-pressed", String(on));
    });
  };

  const updateNote = () => {
    const note = root.querySelector("[data-demo-note]") || document.querySelector("[data-demo-note]");
    if (note) note.textContent = ALGO_NOTES[state.algo] || "";
    if (paramTitle) paramTitle.textContent = PARAM_TITLES[state.algo] || "Hyperparameters";
    paramGroups.forEach((group) => {
      group.hidden = group.dataset.paramGroup !== state.algo;
    });
  };

  const updateMetrics = () => {
    const metricBox = root.querySelector("[data-demo-metric]") || document.querySelector("[data-demo-metric]");
    const valueBox = root.querySelector("[data-demo-value]");
    const labelBox = root.querySelector("[data-demo-metric-label]");
    const samplesBox = root.querySelector("[data-demo-samples]");
    const timeBox = root.querySelector("[data-demo-time]");
    const r = state.result;
    if (metricBox) {
      if (!r) metricBox.textContent = "—";
      else if (r.metric === "inertia") metricBox.textContent = "inertia " + Number(r.value).toFixed(3);
      else metricBox.textContent = "train accuracy " + Number(r.value).toFixed(2);
    }
    if (valueBox) valueBox.textContent = r ? Number(r.value).toFixed(r.metric === "inertia" ? 3 : 2) : "—";
    if (labelBox) labelBox.textContent = r ? r.metric : "metric";
    if (samplesBox) samplesBox.textContent = String(state.points.length);
    if (timeBox) timeBox.textContent = r && r.ms !== undefined ? r.ms + " ms" : "—";
  };

  const render = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const W = Math.round(rect.width * dpr);
    const H = Math.round(rect.height * dpr);
    if (canvas.width !== W || canvas.height !== H) {
      canvas.width = W;
      canvas.height = H;
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const pal = palette();
    ctx.fillStyle = rgba(pal.bg, 1);
    ctx.fillRect(0, 0, W, H);

    const r = state.result;
    if (r && Array.isArray(r.grid) && r.gw > 0 && r.gh > 0) {
      const gw = r.gw, gh = r.gh;
      const cellW = W / gw, cellH = H / gh;
      for (let j = 0; j < gh; j++) {
        for (let i = 0; i < gw; i++) {
          const digit = Number(r.grid[j * gw + i]) || 0;
          const col = mix(pal.c0, pal.c1, digit / 9);
          ctx.fillStyle = rgba(col, 1);
          ctx.fillRect(Math.floor(i * cellW), Math.floor(j * cellH), Math.ceil(cellW) + 1, Math.ceil(cellH) + 1);
        }
      }

      const strokeBoundary = (drawSegments) => {
        ctx.save();
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        drawSegments();
        ctx.strokeStyle = rgba(pal.bg, 0.5);
        ctx.lineWidth = 3.2 * dpr;
        ctx.stroke();
        ctx.strokeStyle = rgba(pal.ink, 0.72);
        ctx.lineWidth = 1.45 * dpr;
        ctx.stroke();
        ctx.restore();
      };

      if (state.algo === "kmeans") {
        // Voronoi partition lines along cluster-label transitions between adjacent cells.
        strokeBoundary(() => {
          for (let j = 0; j < gh; j++) {
            for (let i = 0; i < gw; i++) {
              const v = Math.round(Number(r.grid[j * gw + i]) || 0);
              if (i + 1 < gw) {
                const vr = Math.round(Number(r.grid[j * gw + i + 1]) || 0);
                if (v !== vr) {
                  const x = (i + 1) * cellW;
                  ctx.moveTo(x, j * cellH);
                  ctx.lineTo(x, (j + 1) * cellH);
                }
              }
              if (j + 1 < gh) {
                const vd = Math.round(Number(r.grid[(j + 1) * gw + i]) || 0);
                if (v !== vd) {
                  const y = (j + 1) * cellH;
                  ctx.moveTo(i * cellW, y);
                  ctx.lineTo((i + 1) * cellW, y);
                }
              }
            }
          }
        });
      } else {
        // Marching-squares iso-contour at p = 0.5 (level 4.5 on the 0..9 grid scale).
        const level = 4.5;
        const val = (ix, jy) => Number(r.grid[jy * gw + ix]) || 0;
        const interp = (v1, v2) => {
          const dv = v2 - v1;
          if (Math.abs(dv) < 1e-9) return 0.5;
          return Math.max(0, Math.min(1, (level - v1) / dv));
        };
        strokeBoundary(() => {
          for (let j = 0; j < gh - 1; j++) {
            const y0 = (j + 0.5) * cellH;
            const y1 = (j + 1.5) * cellH;
            for (let i = 0; i < gw - 1; i++) {
              const x0 = (i + 0.5) * cellW;
              const x1 = (i + 1.5) * cellW;
              const tl = val(i, j);
              const tr = val(i + 1, j);
              const br = val(i + 1, j + 1);
              const bl = val(i, j + 1);
              const code =
                (tl >= level ? 8 : 0) |
                (tr >= level ? 4 : 0) |
                (br >= level ? 2 : 0) |
                (bl >= level ? 1 : 0);
              if (code === 0 || code === 15) continue;
              const top = [x0 + interp(tl, tr) * cellW, y0];
              const right = [x1, y0 + interp(tr, br) * cellH];
              const bottom = [x0 + interp(bl, br) * cellW, y1];
              const left = [x0, y0 + interp(tl, bl) * cellH];
              const seg = (a, b) => {
                ctx.moveTo(a[0], a[1]);
                ctx.lineTo(b[0], b[1]);
              };
              switch (code) {
                case 1:
                case 14: seg(left, bottom); break;
                case 2:
                case 13: seg(bottom, right); break;
                case 3:
                case 12: seg(left, right); break;
                case 4:
                case 11: seg(top, right); break;
                case 5: {
                  const center = (tl + tr + br + bl) * 0.25;
                  if (center >= level) { seg(left, top); seg(bottom, right); }
                  else { seg(left, bottom); seg(top, right); }
                  break;
                }
                case 6:
                case 9: seg(top, bottom); break;
                case 7:
                case 8: seg(left, top); break;
                case 10: {
                  const center = (tl + tr + br + bl) * 0.25;
                  if (center >= level) { seg(left, bottom); seg(top, right); }
                  else { seg(left, top); seg(bottom, right); }
                  break;
                }
                default: break;
              }
            }
          }
        });
      }
    }

    const ticks = [0.25, 0.5, 0.75];
    ctx.save();
    ctx.strokeStyle = rgba(pal.ink, 0.08);
    ctx.lineWidth = Math.max(1, dpr * 0.75);
    ticks.forEach((t) => {
      const gx = Math.round(t * W) + 0.5;
      const gy = Math.round((1 - t) * H) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, H);
      ctx.moveTo(0, gy);
      ctx.lineTo(W, gy);
      ctx.stroke();
    });
    const tickLen = 4.5 * dpr;
    ctx.strokeStyle = rgba(pal.ink, 0.28);
    ctx.lineWidth = Math.max(1, dpr * 0.9);
    ticks.forEach((t) => {
      const gx = Math.round(t * W) + 0.5;
      const gy = Math.round((1 - t) * H) + 0.5;
      ctx.beginPath();
      ctx.moveTo(gx, H);
      ctx.lineTo(gx, H - tickLen);
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, tickLen);
      ctx.moveTo(0, gy);
      ctx.lineTo(tickLen, gy);
      ctx.moveTo(W, gy);
      ctx.lineTo(W - tickLen, gy);
      ctx.stroke();
    });
    const cx = Math.round(0.5 * W) + 0.5;
    const cy = Math.round(0.5 * H) + 0.5;
    const arm = 5 * dpr;
    ctx.beginPath();
    ctx.moveTo(cx - arm, cy);
    ctx.lineTo(cx + arm, cy);
    ctx.moveTo(cx, cy - arm);
    ctx.lineTo(cx, cy + arm);
    ctx.stroke();

    ctx.font = Math.round(9 * dpr) + 'px "IBM Plex Mono", Consolas, monospace';
    ctx.fillStyle = rgba(pal.ink, 0.42);
    ctx.textBaseline = "bottom";
    ctx.textAlign = "center";
    ticks.forEach((t) => {
      ctx.fillText(t.toFixed(2), t * W, H - 6 * dpr);
    });
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ticks.forEach((t) => {
      ctx.fillText(t.toFixed(2), 7 * dpr, (1 - t) * H);
    });
    ctx.restore();

    const radius = Math.max(3.4, Math.min(W, H) * 0.013) * dpr;
    for (const p of state.points) {
      const px = p.x * W;
      const py = (1 - p.y) * H;
      ctx.lineCap = "round";
      if (p.c === 0) {
        ctx.beginPath();
        ctx.arc(px, py, radius * 0.74, 0, Math.PI * 2);
        ctx.fillStyle = rgba(pal.bg, 0.94);
        ctx.fill();
        ctx.strokeStyle = rgba(pal.ink, 0.94);
        ctx.lineWidth = 1.7 * dpr;
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.moveTo(px - radius * 0.85, py);
        ctx.lineTo(px + radius * 0.85, py);
        ctx.moveTo(px, py - radius * 0.85);
        ctx.lineTo(px, py + radius * 0.85);
        ctx.strokeStyle = rgba(pal.bg, 0.94);
        ctx.lineWidth = radius * 0.95;
        ctx.stroke();
        ctx.strokeStyle = rgba(pal.ink, 0.96);
        ctx.lineWidth = radius * 0.36;
        ctx.stroke();
      }
    }

    if (r && state.algo === "kmeans" && Array.isArray(r.centroids)) {
      for (const c of r.centroids) {
        if (!Array.isArray(c) || c.length < 2) continue;
        const px = c[0] * W;
        const py = (1 - c[1]) * H;
        ctx.strokeStyle = rgba(pal.ink, 0.9);
        ctx.lineWidth = 1.8 * dpr;
        ctx.beginPath();
        ctx.arc(px, py, radius * 2.1, 0, Math.PI * 2);
        ctx.moveTo(px - radius * 3, py);
        ctx.lineTo(px + radius * 3, py);
        ctx.moveTo(px, py - radius * 3);
        ctx.lineTo(px, py + radius * 3);
        ctx.stroke();
      }
    }
  };

  const train = async () => {
    state.timer = 0;
    if (!state.engine) return;
    if (state.points.length < 2) {
      state.result = null;
      state.error = "";
      setStatus("Add at least two samples to train.", "");
      updateMetrics();
      render();
      return;
    }
    const request = {
      algo: state.algo,
      points: state.points,
      k: state.algo === "knn" ? state.k : state.algo === "kmeans" ? state.params.kmeans_k : 1,
      alpha: state.params.alpha,
      c: state.params.c,
      n_estimators: state.algo === "forest" ? state.params.forest_trees : state.params.gbdt_trees,
      max_depth: state.algo === "forest" ? state.params.forest_depth : state.params.gbdt_depth,
      gw: wide ? 120 : 96,
      gh: wide ? 64 : 64,
    };
    const started = performance.now();
    try {
      const text = state.engine.moonml_train(JSON.stringify(request));
      const response = JSON.parse(text);
      const ms = Math.max(1, Math.round(performance.now() - started));
      if (!response.ok) {
        state.result = null;
        state.error = response.error || "fit failed";
        setStatus("Engine refused the request: " + state.error, "error");
        updateMetrics();
        render();
        return;
      }
      response.ms = ms;
      state.result = response;
      state.error = "";
      setStatus("", "");
      updateMetrics();
      render();
    } catch (err) {
      state.result = null;
      setStatus("Training failed: " + (err && err.message ? err.message : String(err)), "error");
      updateMetrics();
      render();
    }
  };

  const scheduleTrain = () => {
    if (state.timer) return;
    state.timer = window.setTimeout(train, 24);
  };

  const loadDataset = async () => {
    if (!state.engine) return;
    try {
      const text = state.engine.moonml_dataset(state.dataset);
      const ds = JSON.parse(text);
      if (!ds.ok) {
        setStatus("Dataset failed: " + (ds.error || "unknown"), "error");
        return;
      }
      state.points = ds.points.map((p) => ({ x: Number(p.x), y: Number(p.y), c: Number(p.c) > 0 ? 1 : 0 }));
      scheduleTrain();
    } catch (err) {
      setStatus("Dataset failed: " + (err && err.message ? err.message : String(err)), "error");
    }
  };

  algoButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.algo = btn.dataset.algo;
      syncButtons();
      updateNote();
      scheduleTrain();
    });
  });
  classButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.cls = Number(btn.dataset.class);
      syncButtons();
    });
  });
  datasetButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dataset = btn.dataset.dataset;
      syncButtons();
      loadDataset();
    });
  });
  root.querySelectorAll("[data-demo-reset]").forEach((btn) => {
    btn.addEventListener("click", () => loadDataset());
  });
  root.querySelectorAll("[data-demo-clear]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.points = [];
      scheduleTrain();
    });
  });
  if (kInput) {
    state.k = Number(kInput.value) || 5;
    if (kOut) kOut.textContent = String(state.k);
    kInput.addEventListener("input", () => {
      state.k = Number(kInput.value) || 1;
      if (kOut) kOut.textContent = String(state.k);
      if (state.algo === "knn") scheduleTrain();
    });
  }
  paramInputs.forEach((input) => {
    const key = input.dataset.param;
    const out = root.querySelector('[data-param-out="' + key + '"]');
    if (key in state.params) {
      const val = Number(input.value);
      if (!Number.isNaN(val)) state.params[key] = val;
      if (out) out.textContent = String(state.params[key]);
    }
    input.addEventListener("input", () => {
      const val = Number(input.value);
      if (!Number.isNaN(val)) state.params[key] = val;
      if (out) out.textContent = String(val);
      scheduleTrain();
    });
  });

  canvas.addEventListener("pointerdown", (event) => {
    const rect = canvas.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = 1 - (event.clientY - rect.top) / rect.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    if (event.shiftKey || event.button === 2) {
      let best = -1;
      let bestD = 0.055;
      state.points.forEach((p, i) => {
        const d = Math.hypot(p.x - x, p.y - y);
        if (d < bestD) { bestD = d; best = i; }
      });
      if (best >= 0) state.points.splice(best, 1);
    } else {
      state.points.push({ x, y, c: state.cls });
    }
    event.preventDefault();
    scheduleTrain();
  });
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());

  if (window.ResizeObserver) new ResizeObserver(() => render()).observe(canvas);
  window.addEventListener("resize", () => render());
  document.addEventListener("moonml:theme", () => render());

  syncButtons();
  updateNote();
  updateMetrics();
  render();

  loadEngine()
    .then((engine) => {
      state.engine = engine;
      updateMetrics();
      return loadDataset();
    })
    .catch(() => {
      const metricBox = root.querySelector("[data-demo-metric]") || document.querySelector("[data-demo-metric]");
      if (metricBox) metricBox.textContent = "static preview";
      setStatus("Static preview (compile browser bundle for live execution)", "");
    });
}

window.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("[data-demo]").forEach(mount);
});
