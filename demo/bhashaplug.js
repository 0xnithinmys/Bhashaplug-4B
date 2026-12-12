/*!
 * BhashaPlug: one-line, code-safe website translation into Indian languages.
 *
 *   <script src="bhashaplug.js" data-server="https://your-server" data-langs="hi,ta,te,bn,mr,kn,gu,ml"></script>
 *
 * Sends each text block (with its inline HTML) to a BhashaPlug server, then puts the
 * translation back ONLY if every tag, placeholder, URL and entity survived unchanged.
 * Anything that fails the check stays in English, so the plug-in can never break a page.
 */
(function () {
  "use strict";
  var me = document.currentScript;
  var SERVER = (me && me.dataset.server !== undefined) ? me.dataset.server : "http://localhost:8000";
  var LANGS = ((me && me.dataset.langs) || "hi,ta,te,bn,mr,kn,gu,ml").split(",");
  var NAMES = { hi: "हिन्दी", ta: "தமிழ்", te: "తెలుగు", bn: "বাংলা", mr: "मराठी", kn: "ಕನ್ನಡ", gu: "ગુજરાતી", ml: "മലയാളം", en: "English" };
  var BLOCK = "p,li,h1,h2,h3,h4,h5,h6,td,th,dt,dd,label,button,a,figcaption,blockquote,summary,legend,option,span,div";
  var ATTRS = ["placeholder", "title", "alt", "aria-label"];
  var SKIP = "script,style,code,pre,kbd,samp,noscript,textarea,[translate=no],.notranslate,#bhashaplug";

  // Same protected-token rule as the server-side verifier (bhasha/verify.py).
  var PROTECTED = /<!--[\s\S]*?-->|<\/?[a-zA-Z][a-zA-Z0-9-]*(?:\s[^<>]*?)?\/?>|%(?:\d+\$)?[-+ 0#]*\d*(?:\.\d+)?[sdifuxXeEgGc%]|\{\{\s*[\w.$-]+\s*\}\}|\$\{[^}]+\}|\{\s*\$?[\w.-]+\s*\}|\[[a-z_]+[^\]]*\]|https?:\/\/[^\s<>"']+|[\w.+-]+@[\w-]+\.[\w.-]+|&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);/g;

  function tokens(s) { return (s.match(PROTECTED) || []).slice().sort().join("\u0000"); }
  function codeSafe(src, out) { return !!out && tokens(src) === tokens(out); }

  var original = new Map();   // element -> original innerHTML
  var originalAttr = [];      // [element, attr, value]
  var cache = {};             // lang -> {source: translation}

  function isLeafBlock(el) {
    if (el.closest(SKIP)) return false;
    if (!el.textContent || !/[A-Za-z]{2}/.test(el.textContent)) return false;
    // A leaf block contains no other block element we would translate separately.
    for (var c = el.firstElementChild; c; c = c.nextElementSibling) {
      if (c.matches(BLOCK) && !c.matches("a,span,button,label")) return false;
      if (c.matches("span,a") && c.querySelector(BLOCK.replace(/(^|,)(a|span)(?=,|$)/g, ""))) return false;
    }
    return true;
  }

  function collect() {
    var blocks = [];
    document.querySelectorAll(BLOCK).forEach(function (el) {
      if (original.has(el) || !isLeafBlock(el)) return;
      if (el.parentElement && el.parentElement.closest(BLOCK) && isLeafBlock(el.parentElement.closest(BLOCK))) return;
      original.set(el, el.innerHTML.trim());
      blocks.push(el);
    });
    ATTRS.forEach(function (a) {
      document.querySelectorAll("[" + a + "]").forEach(function (el) {
        if (el.closest(SKIP)) return;
        var v = el.getAttribute(a);
        if (v && /[A-Za-z]{2}/.test(v) && !originalAttr.some(function (x) { return x[0] === el && x[1] === a; }))
          originalAttr.push([el, a, v]);
      });
    });
    return blocks;
  }

  function loadCache(lang) {
    if (!cache[lang]) {
      try { cache[lang] = JSON.parse(localStorage.getItem("bhashaplug:" + lang) || "{}"); } catch (e) { cache[lang] = {}; }
    }
    return cache[lang];
  }
  function saveCache(lang) { try { localStorage.setItem("bhashaplug:" + lang, JSON.stringify(cache[lang])); } catch (e) {} }

  function translateAll(lang) {
    collect();
    var c = loadCache(lang);
    var sources = [];
    original.forEach(function (src) { if (!(src in c)) sources.push(src); });
    originalAttr.forEach(function (x) { if (!(x[2] in c)) sources.push(x[2]); });
    sources = Array.from(new Set(sources));
    var batches = [];
    for (var i = 0; i < sources.length; i += 40) batches.push(sources.slice(i, i + 40));
    return Promise.all(batches.map(function (b) {
      return fetch(SERVER + "/translate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lang: lang, texts: b })
      }).then(function (r) { return r.json(); }).then(function (j) {
        b.forEach(function (s, k) { if (codeSafe(s, j.translations[k])) c[s] = j.translations[k]; });
      }).catch(function () {});
    })).then(function () {
      saveCache(lang);
      original.forEach(function (src, el) { if (c[src]) el.innerHTML = c[src]; });
      originalAttr.forEach(function (x) { if (c[x[2]]) x[0].setAttribute(x[1], c[x[2]]); });
      document.documentElement.lang = lang;
    });
  }

  function restore() {
    original.forEach(function (src, el) { el.innerHTML = src; });
    originalAttr.forEach(function (x) { x[0].setAttribute(x[1], x[2]); });
    document.documentElement.lang = "en";
  }

  function widget() {
    var box = document.createElement("div");
    box.id = "bhashaplug";
    box.setAttribute("translate", "no");
    box.style.cssText = "position:fixed;right:16px;bottom:16px;z-index:2147483647;font:14px system-ui,sans-serif;" +
      "background:#fff;border:1px solid #ddd;border-radius:10px;box-shadow:0 4px 16px rgba(0,0,0,.12);padding:6px 8px";
    var sel = document.createElement("select");
    sel.setAttribute("aria-label", "Language");
    sel.style.cssText = "border:0;font:inherit;background:transparent;cursor:pointer";
    ["en"].concat(LANGS).forEach(function (l) {
      var o = document.createElement("option"); o.value = l; o.textContent = NAMES[l] || l; sel.appendChild(o);
    });
    sel.value = localStorage.getItem("bhashaplug:lang") || "en";
    sel.onchange = function () {
      localStorage.setItem("bhashaplug:lang", sel.value);
      sel.disabled = true;
      restore();
      (sel.value === "en" ? Promise.resolve() : translateAll(sel.value)).then(function () { sel.disabled = false; });
    };
    box.appendChild(sel);
    document.body.appendChild(box);
    if (sel.value !== "en") sel.onchange();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", widget); else widget();
  window.BhashaPlug = { translate: translateAll, restore: restore, codeSafe: codeSafe };
})();
