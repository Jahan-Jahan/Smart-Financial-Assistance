"use strict";

/* Smart Financial Assistance dashboard.
 * Plain JavaScript, no build step, no external requests.
 * All user-controlled text is inserted with textContent, never parsed as HTML. */

const CATEGORIES = ["Food", "Tech", "Utilities", "Transport", "Entertainment", "Health", "Housing", "Savings", "Other"];
const GROUPS = [
  { key: "needs", label: "Needs", target: 50, direction: "max" },
  { key: "wants", label: "Wants", target: 30, direction: "max" },
  { key: "savings", label: "Savings", target: 20, direction: "min" },
];
const MONEY_RE = /^\d{1,10}(\.\d{1,2})?$/;

const state = { user: localStorage.getItem("sfa.user") || "demo", month: currentMonth(), fromReceipt: false };

// ---------------------------------------------------------------- helpers

const $ = (sel) => document.querySelector(sel);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "className") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child != null) node.append(child);
  }
  return node;
}

function pad(n) { return String(n).padStart(2, "0"); }   // function declaration: used by the initial `state` below
function currentMonth() { const d = new Date(); return `${d.getFullYear()}-${pad(d.getMonth() + 1)}`; }
function todayISO() { const d = new Date(); return `${currentMonth()}-${pad(d.getDate())}`; }
function parseMonth(value) { const [y, m] = value.split("-").map(Number); return { year: y, month: m }; }
function daysInMonth(year, month) { return new Date(year, month, 0).getDate(); }

const moneyFmt = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const money = (value) => moneyFmt.format(Number(value));
const percent = (fraction, digits = 0) => `${(fraction * 100).toFixed(digits)}%`;

function userPath(suffix) { return `/users/${encodeURIComponent(state.user)}${suffix}`; }

async function api(method, path, { json, form } = {}) {
  const options = { method, headers: {} };
  if (json !== undefined) { options.headers["Content-Type"] = "application/json"; options.body = JSON.stringify(json); }
  if (form) options.body = form;
  let response;
  try { response = await fetch(path, options); }
  catch { throw new Error("Cannot reach the server. Is it running?"); }
  if (response.status === 204) return null;
  let data = null;
  try { data = await response.json(); } catch { /* non-JSON error body */ }
  if (!response.ok) throw new Error(errorText(data, response.status));
  return data;
}

function errorText(data, status) {
  if (data && typeof data.detail === "string") return data.detail;
  if (data && Array.isArray(data.detail)) {
    return data.detail.map((d) => `${(d.loc || []).slice(1).join(".") || "input"}: ${d.msg}`).join("; ");
  }
  return `Request failed (${status})`;
}

function showError(message) {
  const banner = $("#error-banner");
  banner.textContent = message;
  banner.hidden = !message;
}

const MAX_TOASTS = 4;

function toast(message, level = "ok") {
  const container = $("#toasts");
  const node = el("div", { className: `toast ${level}`, text: message, title: "Click to dismiss", onclick: () => node.remove() });
  container.append(node);
  while (container.children.length > MAX_TOASTS) container.firstElementChild.remove();   // keep the stack short
  setTimeout(() => node.remove(), 7000);
}

function markInvalid(input, bad) { input.classList.toggle("invalid", bad); return !bad; }

// ---------------------------------------------------------------- rendering

function renderKpis(summary) {
  const income = summary.monthly_income;
  const spentShare = income && Number(income) > 0 ? percent(Number(summary.total_spent) / Number(income)) : "n/a";
  const items = [
    ["Spent this month", money(summary.total_spent)],
    ["Transactions", String(summary.transaction_count)],
    ["Monthly income", income == null ? "not set" : money(income)],
    ["Share of income spent", spentShare],
  ];
  $("#kpis").replaceChildren(...items.map(([label, value]) =>
    el("div", { className: "kpi" }, el("div", { className: "label", text: label }), el("div", { className: "value", text: value }))));
}

function renderAlerts(summary) {
  const box = $("#alerts");
  const nodes = summary.alerts.map((a) => el("div", { className: `alert ${a.severity}` },
    el("span", { className: `chip ${a.severity}`, text: a.severity }), el("span", { text: a.message })));
  if (!nodes.length) nodes.push(el("p", { className: "empty", text: "No alerts. You are within your budgets." }));
  if (summary.monthly_income != null && !summary.month_is_over) {
    nodes.push(el("p", { className: "muted small", text: "Savings shortfall is only evaluated once the month has closed." }));
  }
  box.replaceChildren(...nodes);
}

function renderCategoryChart(summary) {
  const entries = Object.entries(summary.by_category).map(([c, v]) => [c, Number(v)]).sort((a, b) => b[1] - a[1]);
  const box = $("#category-chart");
  if (!entries.length) { box.replaceChildren(el("p", { className: "empty", text: "Nothing spent yet." })); return; }
  const max = entries[0][1] || 1;
  const total = entries.reduce((s, [, v]) => s + v, 0) || 1;
  box.replaceChildren(...entries.map(([category, value]) => {
    const fill = el("div", { className: "fill" });
    fill.style.width = `${(value / max) * 100}%`;
    return el("div", { className: "bar-row" },
      el("div", { className: "bar-head" }, el("span", { text: category }),
        el("span", { className: "right", text: `${money(value)} (${percent(value / total)})` })),
      el("div", { className: "track" }, fill));
  }));
}

function renderRuleChart(summary) {
  const box = $("#rule-chart");
  if (summary.monthly_income == null || !Object.keys(summary.group_pct_of_income).length) {
    box.replaceChildren(el("p", { className: "empty", text: "Set your monthly income to see the 50/30/20 breakdown." }));
    return;
  }
  box.replaceChildren(...GROUPS.map((g) => {
    const actual = summary.group_pct_of_income[g.key] || 0;           // fraction of income
    const fill = el("div", { className: "fill" });
    fill.style.width = `${Math.min(actual * 100, 100)}%`;
    const tick = el("div", { className: "tick" });
    tick.style.left = `${g.target}%`;
    const goal = g.direction === "min" ? `target at least ${g.target}%` : `target at most ${g.target}%`;
    return el("div", { className: "bar-row" },
      el("div", { className: "bar-head" }, el("span", { text: g.label }),
        el("span", { className: "right", text: `${percent(actual, 1)} of income (${goal})` })),
      el("div", { className: "track" }, fill, tick));
  }));
}

function renderBudgets(summary) {
  const box = $("#budget-status");
  if (!summary.budgets.length) {
    box.replaceChildren(el("p", { className: "empty", text: "No category budgets yet. Add one on the left." }));
    return;
  }
  box.replaceChildren(...summary.budgets.map((b) => {
    const fill = el("div", { className: `fill ${b.severity || "ok"}` });
    fill.style.width = `${Math.min(b.pct_used * 100, 100)}%`;
    return el("div", { className: "bar-row" },
      el("div", { className: "bar-head" }, el("span", { text: b.category }),
        el("span", { className: "right", text: `${money(b.spent)} / ${money(b.allocated)} (${percent(b.pct_used)})` })),
      el("div", { className: "track" }, fill));
  }));
}

function renderTransactions(transactions) {
  const rows = [...transactions].reverse().map((t) => {
    const dots = el("span", { className: "dots", title: `Necessity ${t.necessity_score} of 5` },
      ...[1, 2, 3, 4, 5].map((i) => el("i", { className: i <= t.necessity_score ? "on" : "" })));
    const remove = el("button", { type: "button", className: "icon-btn", title: "Delete transaction", "aria-label": `Delete ${t.raw_description}`,
      onclick: () => deleteTransaction(t) }, "\u2715");
    return el("tr", {},
      el("td", { text: t.transaction_date }),
      el("td", { text: t.merchant_name && t.merchant_name !== t.raw_description ? `${t.raw_description} (${t.merchant_name})` : t.raw_description }),
      el("td", {}, el("span", { className: "badge", text: t.category })),
      el("td", { className: "num", text: money(t.amount) }),
      el("td", {}, dots),
      el("td", { className: "muted", text: t.source }),
      el("td", {}, remove));
  });
  $("#txn-table tbody").replaceChildren(...rows);
  $("#txn-empty").hidden = rows.length > 0;
  $("#txn-table").hidden = rows.length === 0;
}

function renderHistory(events) {
  const items = events.slice(0, 20).map((e) => el("li", {},
    el("span", { className: `chip ${e.severity}`, text: e.severity }),
    el("span", { text: e.message }),
    el("time", { text: new Date(e.created_at).toLocaleString() })));
  if (!items.length) items.push(el("li", { className: "muted", text: "No alerts yet." }));
  $("#history").replaceChildren(...items);
}

// ---------------------------------------------------------------- data loading

async function refresh() {
  showError("");
  const { year, month } = parseMonth(state.month);
  try {
    const [summary, transactions, advisories] = await Promise.all([
      api("GET", userPath(`/summary?year=${year}&month=${month}`)),
      api("GET", userPath(`/transactions?year=${year}&month=${month}`)),
      api("GET", userPath("/advisories?limit=20")),
    ]);
    renderKpis(summary); renderAlerts(summary); renderCategoryChart(summary);
    renderRuleChart(summary); renderBudgets(summary); renderTransactions(transactions); renderHistory(advisories);
    if (summary.monthly_income != null && document.activeElement !== $("#income-amount")) {
      $("#income-amount").value = Number(summary.monthly_income).toFixed(2);
    }
  } catch (err) {
    showError(err.message);
  }
}

// ---------------------------------------------------------------- actions

function selectedMonthDate(day) {
  const { year, month } = parseMonth(state.month);
  return `${state.month}-${pad(Math.min(day, daysInMonth(year, month)))}`;
}

async function postTransaction(body) {
  return api("POST", userPath("/transactions"), { json: body });
}

function announce(result) {
  const c = result.classification;
  toast(`Saved as ${c.category} (${c.source}, ${percent(c.confidence)}), necessity ${result.necessity.score}/5.`);
  for (const advice of result.advisories) toast(advice.message, advice.severity);
}

async function onSaveTransaction(event) {
  event.preventDefault();
  const amount = $("#txn-amount"), date = $("#txn-date"), description = $("#txn-description");
  const amountOk = markInvalid(amount, !MONEY_RE.test(amount.value.trim()) || Number(amount.value) <= 0);
  const dateOk = markInvalid(date, !date.value);
  const descOk = markInvalid(description, !description.value.trim());
  if (!(amountOk && dateOk && descOk)) {
    showError("Please enter a positive amount (up to 2 decimals), a date and a description.");
    return;
  }
  showError("");
  const category = $("#txn-category").value;
  const button = $("#txn-save");
  button.disabled = true;
  try {
    const result = await postTransaction({
      amount: amount.value.trim(),
      transaction_date: date.value,
      description: description.value.trim(),
      merchant_name: $("#txn-merchant").value.trim() || null,
      category: category === "auto" ? null : category,
      source: state.fromReceipt ? "ocr" : "manual",
    });
    announce(result);
    resetTransactionForm();
    // Show the month the transaction belongs to, so it is visible right away.
    const savedMonth = result.transaction.transaction_date.slice(0, 7);
    if (savedMonth !== state.month) { state.month = savedMonth; $("#month").value = savedMonth; }
    await refresh();
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false;
  }
}

function resetTransactionForm() {
  $("#txn-form").reset();
  $("#txn-date").value = todayISO();
  $("#txn-category").value = "auto";
  state.fromReceipt = false;
  $("#receipt-review").hidden = true;
}

async function deleteTransaction(t) {
  if (!confirm(`Delete "${t.raw_description}" (${money(t.amount)})?`)) return;
  try { await api("DELETE", userPath(`/transactions/${encodeURIComponent(t.id)}`)); await refresh(); }
  catch (err) { showError(err.message); }
}

async function onScanReceipt(event) {
  const file = event.target.files[0];
  event.target.value = "";           // allow selecting the same file again
  if (!file) return;
  showError("");
  const label = document.querySelector(".file-btn");
  label.firstChild.textContent = "Reading receipt... ";
  try {
    const form = new FormData();
    form.append("file", file);
    const receipt = await api("POST", userPath("/receipts/extract"), { form });
    fillFromReceipt(receipt);
  } catch (err) {
    showError(`Receipt scan failed: ${err.message}`);
  } finally {
    label.firstChild.textContent = "Scan receipt ";
  }
}

function fillFromReceipt(receipt) {
  state.fromReceipt = true;
  if (receipt.amount != null) $("#txn-amount").value = String(receipt.amount);
  if (receipt.transaction_date) $("#txn-date").value = receipt.transaction_date;
  if (receipt.merchant_name) {
    $("#txn-merchant").value = receipt.merchant_name;
    $("#txn-description").value = receipt.merchant_name;
  }
  if (receipt.suggested_category) $("#txn-category").value = receipt.suggested_category.category;

  const suggestion = receipt.suggested_category;
  $("#receipt-fields").replaceChildren(
    ...[
      ["Merchant", receipt.merchant_name || "not found"],
      ["Total", receipt.amount != null ? money(receipt.amount) : "not found"],
      ["Date", receipt.transaction_date || "not found"],
      ["Suggested category", suggestion ? `${suggestion.category} (${percent(suggestion.confidence)})` : "none"],
      ["OCR confidence", percent(receipt.confidence)],
    ].flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
  $("#receipt-warnings").replaceChildren(...receipt.warnings.map((w) => el("li", { text: w })));
  $("#receipt-raw").textContent = receipt.raw_text || "(nothing recognized)";
  $("#receipt-review").hidden = false;
}

async function onSaveIncome(event) {
  event.preventDefault();
  const input = $("#income-amount");
  if (!markInvalid(input, !MONEY_RE.test(input.value.trim()) || Number(input.value) <= 0)) {
    showError("Income must be a positive amount."); return;
  }
  try { await api("PUT", userPath("/income"), { json: { monthly_income: input.value.trim() } }); toast("Income saved."); await refresh(); }
  catch (err) { showError(err.message); }
}

async function onSaveBudget(event) {
  event.preventDefault();
  const input = $("#budget-amount");
  if (!markInvalid(input, !MONEY_RE.test(input.value.trim()) || Number(input.value) <= 0)) {
    showError("Budget must be a positive amount."); return;
  }
  const category = $("#budget-category").value;
  try {
    await api("PUT", userPath(`/budgets/${encodeURIComponent(category)}`), { json: { allocated_amount: input.value.trim() } });
    toast(`${category} budget saved.`); input.value = ""; await refresh();
  } catch (err) { showError(err.message); }
}

async function loadDemoData() {
  if (!confirm(`Add sample income, budgets and transactions for user "${state.user}" in ${state.month}?`)) return;
  const samples = [
    [1, "1200", "Monthly rent payment"], [3, "64.20", "Whole Foods grocery"], [5, "15.99", "Netflix"],
    [9, "72.00", "concert tickets"], [12, "9.50", "Starbucks coffee"], [20, "450", "new laptop at electronics store"],
  ];
  try {
    await api("PUT", userPath("/income"), { json: { monthly_income: "3000" } });
    await api("PUT", userPath("/budgets/Entertainment"), { json: { allocated_amount: "100" } });
    await api("PUT", userPath("/budgets/Food"), { json: { allocated_amount: "400" } });
    for (const [day, amount, description] of samples) {
      const result = await postTransaction({ amount, transaction_date: selectedMonthDate(day), description, source: "manual" });
      for (const advice of result.advisories) toast(advice.message, advice.severity);
    }
    toast("Demo data loaded.");
    await refresh();
  } catch (err) { showError(err.message); }
}

// ---------------------------------------------------------------- init

function init() {
  for (const select of [$("#txn-category"), $("#budget-category")]) {
    if (select.id === "txn-category") select.append(el("option", { value: "auto", text: "Auto-detect" }));
    for (const c of CATEGORIES) select.append(el("option", { value: c, text: c }));
  }
  $("#budget-category").value = "Entertainment";
  $("#user-id").value = state.user;
  $("#month").value = state.month;
  $("#txn-date").value = todayISO();

  $("#controls").addEventListener("submit", (event) => {
    event.preventDefault();
    const user = $("#user-id").value.trim();
    if (!user || !/^[\w.\-@]+$/.test(user)) { showError("User id may contain letters, digits, dots, dashes, underscores and @ only."); return; }
    state.user = user;
    localStorage.setItem("sfa.user", user);
    state.month = $("#month").value || currentMonth();
    refresh();
  });
  $("#month").addEventListener("change", () => { state.month = $("#month").value || currentMonth(); refresh(); });
  $("#demo-btn").addEventListener("click", loadDemoData);
  $("#txn-form").addEventListener("submit", onSaveTransaction);
  $("#income-form").addEventListener("submit", onSaveIncome);
  $("#budget-form").addEventListener("submit", onSaveBudget);
  $("#receipt-file").addEventListener("change", onScanReceipt);
  $("#receipt-discard").addEventListener("click", resetTransactionForm);
  refresh();
}

document.addEventListener("DOMContentLoaded", init);
