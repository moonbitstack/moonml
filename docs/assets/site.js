(function () {
  "use strict";

  const root = document.documentElement;
  const LS_THEME = "moonml:theme";
  const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  const store = {
    get(key) {
      try { return sessionStorage.getItem(key); } catch (err) { return null; }
    },
    set(key, value) {
      try { sessionStorage.setItem(key, value); } catch (err) { /* storage may be blocked */ }
    },
    remove(key) {
      try { sessionStorage.removeItem(key); } catch (err) { /* storage may be blocked */ }
    },
  };

  /* ---------- guard dragging and whole-page select-all ---------- */
  document.addEventListener("dragstart", (event) => {
    const target = event.target;
    if (target && target.closest && target.closest("img, svg, canvas, a")) {
      event.preventDefault();
    }
  });
  document.addEventListener("keydown", (event) => {
    const isSelectAll = (event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === "a";
    if (!isSelectAll) return;
    const active = document.activeElement;
    const tag = active && active.tagName ? active.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "textarea") return;
    const selection = window.getSelection();
    const withinPre = (node) => {
      if (!node) return null;
      const el = node.nodeType === 1 ? node : node.parentElement;
      return el && el.closest ? el.closest("pre") : null;
    };
    const pre =
      (active && active.closest ? active.closest("pre") : null) ||
      (event.target && event.target.closest ? event.target.closest("pre") : null) ||
      (selection && selection.rangeCount ? withinPre(selection.anchorNode) : null);
    if (pre) {
      const range = document.createRange();
      range.selectNodeContents(pre);
      if (selection) {
        selection.removeAllRanges();
        selection.addRange(range);
      }
      event.preventDefault();
      return;
    }
    event.preventDefault();
  });

  /* ---------- copy buttons ---------- */
  const flashLabel = (button, ok) => {
    const old = button.textContent;
    button.textContent = ok ? "Copied" : "Select code";
    window.setTimeout(() => { button.textContent = old; }, 1400);
  };
  const copyText = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (err) {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (copyErr) { ok = false; }
      area.remove();
      return ok;
    }
  };
  document.querySelectorAll("[data-copy-text]").forEach((button) => {
    button.addEventListener("click", async () => {
      const ok = await copyText(button.getAttribute("data-copy-text") || "");
      const label = button.querySelector(".cp") || button;
      flashLabel(label, ok);
    });
  });
  document.querySelectorAll("[data-copy-code]").forEach((button) => {
    button.addEventListener("click", async () => {
      const card = button.closest(".code");
      if (!card) return;
      const pre = card.querySelector("pre");
      const text = pre ? pre.textContent : "";
      const ok = await copyText(text);
      flashLabel(button, ok);
    });
  });

  /* ---------- light MoonBit highlighting for static listings ---------- */
  const KEYWORDS = "let|fn|pub|priv|test|if|else|for|in|match|guard|try|catch|raise|type|struct|enum|trait|impl|return|true|false|async|mut|extern|suberror|using|derive";
  const TOKEN = new RegExp("(\\/\\/[^\\n]*)|(\"(?:\\\\.|[^\"\\\\])*\")|\\b(" + KEYWORDS + ")\\b|\\b(\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)\\b", "g");
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  document.querySelectorAll("pre.code[data-lang='mbt']").forEach((pre) => {
    if (pre.dataset.highlighted === "1") return;
    const source = pre.textContent;
    let out = "";
    let last = 0;
    TOKEN.lastIndex = 0;
    let m;
    while ((m = TOKEN.exec(source)) !== null) {
      if (m.index > last) out += esc(source.slice(last, m.index));
      if (m[1]) out += '<span class="com">' + esc(m[1]) + "</span>";
      else if (m[2]) out += '<span class="strl">' + esc(m[2]) + "</span>";
      else if (m[3]) out += '<span class="kw">' + esc(m[3]) + "</span>";
      else out += '<span class="num">' + esc(m[4]) + "</span>";
      last = m.index + m[0].length;
    }
    if (last < source.length) out += esc(source.slice(last));
    pre.innerHTML = out;
    pre.dataset.highlighted = "1";
  });

  /* ---------- theme: 4-state toggle (system / light / dark / scheduled) ---------- */
  const THEME_MODES = ["system", "light", "dark", "scheduled"];
  const THEME_LABELS_EN = { system: "System", light: "Light", dark: "Dark", scheduled: "Scheduled" };
  const THEME_LABELS_ZH = { system: "跟随系统", light: "浅色", dark: "深色", scheduled: "定时" };
  const LS_LANG = "moonml:lang";
  let lang = store.get(LS_LANG);
  if (lang !== "zh" && lang !== "en") {
    const langs = navigator.languages && navigator.languages.length ? navigator.languages : [navigator.language || "en"];
    lang = langs.some((l) => String(l).toLowerCase().startsWith("zh")) ? "zh" : "en";
  }
  const getThemeMode = () => {
    const saved = store.get(LS_THEME);
    return THEME_MODES.indexOf(saved) >= 0 ? saved : "system";
  };
  let themeMode = getThemeMode();
  const isScheduledDark = () => {
    const hour = new Date().getHours();
    return hour < 7 || hour >= 19;
  };
  const resolveTheme = () => {
    if (themeMode === "light" || themeMode === "dark") return themeMode;
    if (themeMode === "scheduled") return isScheduledDark() ? "dark" : "light";
    return media && media.matches ? "dark" : "light";
  };
  const themeLabel = document.querySelector("[data-theme-label]");
  const themeButton = document.getElementById("theme-button");
  const applyTheme = () => {
    const resolved = resolveTheme();
    root.setAttribute("data-theme", resolved);
    root.setAttribute("data-theme-mode", themeMode);
    root.style.colorScheme = resolved;
    const labels = lang === "zh" ? THEME_LABELS_ZH : THEME_LABELS_EN;
    const nextIdx = (THEME_MODES.indexOf(themeMode) + 1) % THEME_MODES.length;
    const nextMode = THEME_MODES[nextIdx];
    if (themeLabel) themeLabel.textContent = labels[themeMode];
    if (themeButton) {
      const tip = lang === "zh"
        ? "主题：" + labels[themeMode] + "（点击切换至" + labels[nextMode] + "）"
        : "Theme: " + labels[themeMode] + " (click for " + labels[nextMode] + ")";
      themeButton.setAttribute("aria-label", tip);
      themeButton.title = tip;
    }
    document.dispatchEvent(new CustomEvent("moonml:theme", { detail: { theme: resolved, mode: themeMode } }));
  };
  if (themeButton) {
    themeButton.addEventListener("click", () => {
      const nextIdx = (THEME_MODES.indexOf(themeMode) + 1) % THEME_MODES.length;
      themeMode = THEME_MODES[nextIdx];
      store.set(LS_THEME, themeMode);
      applyTheme();
    });
  }
  if (media && media.addEventListener) media.addEventListener("change", () => { if (themeMode === "system") applyTheme(); });
  if (media && media.addListener) media.addListener(() => { if (themeMode === "system") applyTheme(); });

  /* ---------- language: zh / en bilingual toggle ---------- */
  const langButton = document.getElementById("lang-button");
  const langLabel = document.querySelector("[data-lang-label]");
  const applyLang = () => {
    root.setAttribute("lang", lang);
    document.querySelectorAll("[data-en][data-zh]").forEach((el) => {
      const text = lang === "zh" ? el.getAttribute("data-zh") : el.getAttribute("data-en");
      if (text !== null) el.textContent = text;
    });
    if (langLabel) langLabel.textContent = lang === "zh" ? "中文" : "EN";
    if (langButton) {
      const tip = lang === "zh" ? "切换为英文" : "Switch to Chinese";
      langButton.setAttribute("aria-label", tip);
      langButton.title = tip;
    }
    applyTheme();
    document.dispatchEvent(new CustomEvent("moonml:lang", { detail: { lang } }));
  };
  if (langButton) {
    langButton.addEventListener("click", () => {
      lang = lang === "zh" ? "en" : "zh";
      store.set(LS_LANG, lang);
      applyLang();
    });
  }
  applyLang();

  /* ---------- logo roll: one roll per page load, 1 percent graph, 10 percent boundary, 89 percent main ---------- */
  const LOGO_BOUNDARY = "assets/logo-boundary.svg";
  const LOGO_GRAPH = "assets/logo-graph.svg";
  const FAVICON_BOUNDARY = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 40 40' fill='none'%3E%3Cdefs%3E%3ClinearGradient id='ml-g' x1='5' y1='34' x2='35' y2='6' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0' stop-color='%233f6bf5'/%3E%3Cstop offset='.55' stop-color='%232f8fdc'/%3E%3Cstop offset='1' stop-color='%2325b3a0'/%3E%3C/linearGradient%3E%3C/defs%3E%3Cpath d='M5 28.5 H15 C20 28.5 20 11.5 25 11.5 H35' stroke='url(%23ml-g)' stroke-width='4.4' stroke-linecap='round' stroke-linejoin='round'/%3E%3Ccircle cx='10.4' cy='21.3' r='2.35' stroke='url(%23ml-g)' stroke-width='2' fill='none'/%3E%3Ccircle cx='29.6' cy='21' r='2.45' fill='url(%23ml-g)'/%3E%3C/svg%3E";
  const FAVICON_GRAPH = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1024 1024' fill='none'%3E%3Cdefs%3E%3ClinearGradient id='ml-g' x1='90' y1='934' x2='934' y2='90' gradientUnits='userSpaceOnUse'%3E%3Cstop offset='0' stop-color='%233f6bf5'/%3E%3Cstop offset='.55' stop-color='%232f8fdc'/%3E%3Cstop offset='1' stop-color='%2325b3a0'/%3E%3C/linearGradient%3E%3C/defs%3E%3Cpath d='M783.969295 0.040105a111.995614 111.995614 0 0 1 31.401436 219.511403l-31.998746 200.120162a111.995614 111.995614 0 1 1-167.118788 134.650726l-123.045848-6.805067a79.996867 79.996867 0 1 1-98.065492-122.533868l10.964904-65.704093a79.996867 79.996867 0 1 1 94.71629 15.786049l-10.964904 65.704093c3.199875 3.370535 6.101094 6.997059 8.682327 10.879574l123.045847 6.826399a112.272936 112.272936 0 0 1 66.984043-53.971219l31.998747-200.120162A112.464928 112.464928 0 0 1 682.746592 160.033839h-341.53329a112.294268 112.294268 0 0 1-70.055922 59.602999L213.111653 577.660148a144.07969 144.07969 0 0 1 73.831775 108.945067l438.425495 97.425517a159.993734 159.993734 0 1 1-20.799185 93.713663l-438.446828-97.425517a143.99436 143.99436 0 1 1-147.770212-218.018128L176.419757 204.234774A111.995614 111.995614 0 1 1 341.213302 64.037599h341.53329a111.995614 111.995614 0 0 1 101.222703-63.997494z' fill='url(%23ml-g)'/%3E%3C/svg%3E";
  const roll = Math.random();
  const logoVariant = roll < 0.01 ? "graph" : roll < 0.11 ? "boundary" : "main";
  root.dataset.logo = logoVariant;
  if (logoVariant !== "main") {
    const mark = logoVariant === "graph" ? LOGO_GRAPH : LOGO_BOUNDARY;
    document.querySelectorAll("img[data-logo]").forEach((img) => { img.src = mark; });
    const icon = document.querySelector('link[rel="icon"]');
    if (icon) icon.href = logoVariant === "graph" ? FAVICON_GRAPH : FAVICON_BOUNDARY;
  }

  /* ---------- in-page anchor links scroll smoothly; cross-page hashes land instantly ---------- */
  const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.addEventListener("click", (event) => {
    if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target && event.target.closest ? event.target.closest('a[href*="#"]') : null;
    if (!link || link.target === "_blank") return;
    const url = new URL(link.href, location.href);
    if (url.pathname !== location.pathname || url.search !== location.search || !url.hash) return;
    const target = document.getElementById(decodeURIComponent(url.hash.slice(1)));
    if (!target) return;
    event.preventDefault();
    target.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    history.pushState(null, "", url.hash);
  });

  /* ---------- guide table of contents active section ---------- */
  const tocLinks = Array.from(document.querySelectorAll(".toc a[href^='#']"));
  if (tocLinks.length) {
    const targets = tocLinks.map((a) => document.getElementById(a.getAttribute("href").slice(1))).filter(Boolean);
    const setActive = (id) => {
      tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + id));
    };
    if (targets.length) setActive(targets[0].id);
    if (window.IntersectionObserver && targets.length) {
      const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) setActive(entry.target.id);
        });
      }, { rootMargin: "-22% 0px -68% 0px", threshold: 0 });
      targets.forEach((t) => observer.observe(t));
    }
  }
})();
