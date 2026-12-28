(function () {
  "use strict";

  const input = document.getElementById("api-search");
  if (!input) return;
  const items = Array.from(document.querySelectorAll(".api-item"));
  const packages = Array.from(document.querySelectorAll(".api-pkg"));
  const empty = document.getElementById("api-empty");
  const shown = document.getElementById("api-shown");
  const total = items.length;

  const apply = () => {
    const query = input.value.trim().toLowerCase();
    let visible = 0;
    items.forEach((item) => {
      const haystack = (item.getAttribute("data-search") || item.textContent || "").toLowerCase();
      const hit = !query || haystack.indexOf(query) !== -1;
      item.hidden = !hit;
      if (hit) visible += 1;
    });
    packages.forEach((pkg) => {
      pkg.hidden = !pkg.querySelector(".api-item:not([hidden])");
    });
    if (empty) empty.classList.toggle("show", visible === 0);
    if (shown) shown.textContent = visible + " / " + total;
  };

  input.addEventListener("input", apply);
  document.addEventListener("keydown", (event) => {
    if (event.key === "/" && document.activeElement !== input) {
      const tag = (document.activeElement && document.activeElement.tagName || "").toLowerCase();
      if (tag !== "input" && tag !== "textarea") {
        input.focus();
        event.preventDefault();
      }
    }
  });
  apply();
})();
