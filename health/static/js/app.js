/* Heart Disease Prediction System – small UI helpers (no dependencies). */
(function () {
  "use strict";

  // Dropdown menus
  document.addEventListener("click", function (e) {
    var toggle = e.target.closest("[data-dropdown]");
    document.querySelectorAll(".dropdown.open").forEach(function (d) {
      if (!toggle || d !== toggle.parentElement) d.classList.remove("open");
    });
    if (toggle) {
      e.preventDefault();
      toggle.parentElement.classList.toggle("open");
    }
  });

  // Mobile navigation (public) and sidebar (app)
  var navToggle = document.querySelector(".nav-toggle");
  if (navToggle) navToggle.addEventListener("click", function () {
    document.querySelector(".nav-links").classList.toggle("open");
  });
  var sideToggle = document.querySelector(".sidebar-toggle");
  var sidebar = document.querySelector(".sidebar");
  var backdrop = document.querySelector(".backdrop");
  function closeSidebar() { sidebar.classList.remove("open"); backdrop.classList.remove("open"); }
  if (sideToggle && sidebar) {
    sideToggle.addEventListener("click", function () { sidebar.classList.add("open"); backdrop.classList.add("open"); });
    backdrop.addEventListener("click", closeSidebar);
  }

  // Auto-dismiss toast messages
  document.querySelectorAll(".alert").forEach(function (a) {
    var close = a.querySelector(".alert-close");
    if (close) close.addEventListener("click", function () { a.remove(); });
    setTimeout(function () { a.style.transition = "opacity .4s"; a.style.opacity = "0"; setTimeout(function () { a.remove(); }, 400); }, 6000);
  });

  // Confirmation for dangerous forms
  document.addEventListener("submit", function (e) {
    var msg = e.target.getAttribute("data-confirm");
    if (msg && !window.confirm(msg)) e.preventDefault();
    var busy = e.target.getAttribute("data-busy");
    if (busy && !e.defaultPrevented) {
      var btn = e.target.querySelector("[type=submit]");
      if (btn) { btn.disabled = true; btn.innerHTML = '<i class="fa fa-spinner fa-spin"></i> ' + busy; }
    }
  });

  // Searchable + sortable tables:  <input data-table-search="#id">  and  <th data-sort>
  document.querySelectorAll("[data-table-search]").forEach(function (input) {
    var table = document.querySelector(input.getAttribute("data-table-search"));
    if (!table) return;
    input.addEventListener("input", function () {
      var q = input.value.trim().toLowerCase();
      table.querySelectorAll("tbody tr[data-row]").forEach(function (tr) {
        tr.style.display = tr.textContent.toLowerCase().indexOf(q) === -1 ? "none" : "";
      });
    });
  });
  document.querySelectorAll("table.table th[data-sort]").forEach(function (th) {
    th.addEventListener("click", function () {
      var table = th.closest("table"), tbody = table.tBodies[0];
      var idx = Array.prototype.indexOf.call(th.parentElement.children, th);
      var asc = th.getAttribute("data-dir") !== "asc";
      th.parentElement.querySelectorAll("th").forEach(function (h) { h.removeAttribute("data-dir"); });
      th.setAttribute("data-dir", asc ? "asc" : "desc");
      var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr[data-row]"));
      rows.sort(function (a, b) {
        var x = (a.children[idx].getAttribute("data-value") || a.children[idx].textContent).trim();
        var y = (b.children[idx].getAttribute("data-value") || b.children[idx].textContent).trim();
        var nx = parseFloat(x), ny = parseFloat(y);
        var r = (!isNaN(nx) && !isNaN(ny)) ? nx - ny : x.localeCompare(y);
        return asc ? r : -r;
      });
      rows.forEach(function (r) { tbody.appendChild(r); });
    });
  });

  // Prediction form: fill with sample values (demo helper)
  document.querySelectorAll("[data-fill]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var data = JSON.parse(btn.getAttribute("data-fill"));
      Object.keys(data).forEach(function (k) {
        var el = document.querySelector("[name=" + k + "]");
        if (el) el.value = data[k];
      });
    });
  });

  // Registration: show specialization only for doctors
  var roleInputs = document.querySelectorAll("input[name=role]");
  var catGroup = document.getElementById("group-category");
  function syncRole() {
    if (!catGroup) return;
    var checked = document.querySelector("input[name=role]:checked");
    catGroup.style.display = checked && checked.value === "Doctor" ? "" : "none";
  }
  roleInputs.forEach(function (r) { r.addEventListener("change", syncRole); });
  syncRole();
})();
