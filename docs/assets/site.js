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
    const insidePre = active && active.closest ? active.closest("pre") : null;
    if (insidePre) {
      const range = document.createRange();
      range.selectNodeContents(insidePre);
      const selection = window.getSelection();
      if (selection) {
        selection.removeAllRanges();
        selection.addRange(range);
      }
      event.preventDefault();
      return;
    }
    const target = event.target;
    const targetPre = target && target.closest ? target.closest("pre") : null;
    if (targetPre) {
      const range = document.createRange();
      range.selectNodeContents(targetPre);
      const selection = window.getSelection();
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
      flashLabel(button, ok);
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

  /* ---------- theme: day/night two-state toggle, system on first load ---------- */
  const navEntries = window.performance && performance.getEntriesByType ? performance.getEntriesByType("navigation") : [];
  const isReload = navEntries.length > 0 && navEntries[0].type === "reload";
  if (isReload) store.remove(LS_THEME);
  let manual = store.get(LS_THEME);
  if (manual !== "light" && manual !== "dark") manual = null;
  const resolveTheme = () => {
    if (manual) return manual;
    return media && media.matches ? "dark" : "light";
  };
  const themeLabel = document.querySelector("[data-theme-label]");
  const applyTheme = () => {
    const resolved = resolveTheme();
    root.setAttribute("data-theme", resolved);
    root.style.colorScheme = resolved;
    if (themeLabel) themeLabel.textContent = resolved === "dark" ? "Dark" : "Light";
    document.dispatchEvent(new CustomEvent("moonml:theme", { detail: { theme: resolved } }));
  };
  const themeButton = document.getElementById("theme-button");
  if (themeButton) {
    themeButton.addEventListener("click", () => {
      manual = resolveTheme() === "dark" ? "light" : "dark";
      store.set(LS_THEME, manual);
      applyTheme();
    });
  }
  if (media && media.addEventListener) media.addEventListener("change", () => { if (!manual) applyTheme(); });
  if (media && media.addListener) media.addListener(() => { if (!manual) applyTheme(); });
  applyTheme();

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
