// 公共工具：导航、取数、格式化、表格、图表主题
const PAGES = [["index.html", "总览"], ["pension.html", "① 养老金再平衡"], ["quant.html", "② 量化与做市商"],
  ["buyback.html", "③ 公司回购"], ["fms.html", "④ 主动基金配置"], ["cases.html", "案例复盘"]];

function nav() {
  const cur = location.pathname.split("/").pop() || "index.html";
  const el = document.createElement("nav");
  el.innerHTML = `<div class="wrap"><span class="brand">纳指机械性资金</span>` +
    PAGES.map(([h, t]) => `<a href="${h}" class="${h === cur ? "on" : ""}">${t}</a>`).join("") + `</div>`;
  document.body.prepend(el);
}

async function getJSON(name) {
  // 每次都取最新数据，避免浏览器拿到旧缓存，和新网页对不上
  const r = await fetch(`data/${name}.json?v=${Date.now()}`, { cache: "no-store" });
  return r.json();
}

const $ = (id) => document.getElementById(id);
const isNum = (x) => typeof x === "number" && isFinite(x);
const F = {
  pct: (x, d = 1) => isNum(x) ? (x * 100).toFixed(d) + "%" : "—",
  spct: (x, d = 1) => isNum(x) ? (x > 0 ? "+" : "") + (x * 100).toFixed(d) + "%" : "—",
  num: (x, d = 0) => isNum(x) ? x.toLocaleString("zh-CN", { minimumFractionDigits: d, maximumFractionDigits: d }) : "—",
  snum: (x, d = 0) => isNum(x) ? (x > 0 ? "+" : "") + x.toLocaleString("zh-CN", { minimumFractionDigits: d, maximumFractionDigits: d }) : "—",
  raw: (x) => x === null || x === undefined ? "—" : x,
  pp: (x, d = 0) => isNum(x) ? (x > 0 ? "+" : "") + (x * 100).toFixed(d) + " 个百分点" : "—",
};
const signCls = (x) => isNum(x) ? (x > 0 ? "pos" : x < 0 ? "neg" : "") : "";

function concl(id, items) {
  $(id).innerHTML = `<ol>${items.map((x) => `<li>${x}</li>`).join("")}</ol>`;
}

// cols: [标题, 取值函数或键, 格式函数, {cls:'l', color:true}]
function table(id, cols, rows) {
  const th = cols.map((c) => `<th class="${(c[3] || {}).cls || ""}">${c[0]}</th>`).join("");
  const tr = rows.map((r) => "<tr>" + cols.map((c) => {
    const v = typeof c[1] === "function" ? c[1](r) : r[c[1]];
    const o = c[3] || {};
    const txt = c[2] ? c[2](v, r) : F.raw(v);
    return `<td class="${o.cls || ""} ${o.color ? signCls(v) : ""}">${txt}</td>`;
  }).join("") + "</tr>").join("");
  $(id).innerHTML = `<table><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table>`;
}

function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }
function theme() {
  return { ink: css("--ink"), ink2: css("--ink2"), ink3: css("--ink3"), line: css("--line"), bg: css("--bg"),
    up: css("--up"), down: css("--down"), s1: css("--s1"), s2: css("--s2"), s3: css("--s3"), s4: css("--s4"), accent: css("--accent") };
}
const CHARTS = [];
function chart(id, optFn) {
  const el = $(id); if (!el) return;
  const c = echarts.init(el, null, { renderer: "canvas" });
  const draw = () => {
    const T = theme();
    const o = optFn(T);
    o.textStyle = Object.assign({ color: T.ink2, fontFamily: "inherit" }, o.textStyle || {});
    o.animation = false;
    c.setOption(o, true);
  };
  draw(); CHARTS.push([c, draw]);
  return c;
}
window.addEventListener("resize", () => CHARTS.forEach(([c]) => c.resize()));
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => CHARTS.forEach(([, d]) => d()));

// 坐标轴通用样式
function ax(T, extra = {}) {
  return Object.assign({ axisLine: { lineStyle: { color: T.line } }, axisTick: { show: false },
    axisLabel: { color: T.ink3, fontSize: 11 }, splitLine: { lineStyle: { color: T.line, opacity: 0.6 } } }, extra);
}
function tip(T, extra = {}) {
  return Object.assign({ trigger: "axis", backgroundColor: T.bg, borderColor: T.line, textStyle: { color: T.ink, fontSize: 12 },
    axisPointer: { type: "line", lineStyle: { color: T.ink3 } } }, extra);
}
function legend(T, extra = {}) {
  return Object.assign({ top: 0, left: 0, textStyle: { color: T.ink2, fontSize: 12 }, itemWidth: 14, itemHeight: 8, icon: "roundRect" }, extra);
}
function asofLine(d) { return `数据截至 ${d}。行情和期权每个交易日收盘后更新，其余数据每周一更新。`; }
nav();

// 机制简介里的体量（每天更新）
document.querySelectorAll("[data-size]").forEach(async (el) => {
  try {
    const S = await getJSON("size"); const L = S[el.dataset.size] || [];
    el.innerHTML = L.map((x) => `<p>${x.replace(/^(体量|对比)：/, "<b>$1：</b>")}</p>`).join("");
  } catch (e) { el.remove(); }
});
