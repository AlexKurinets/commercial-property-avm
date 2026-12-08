/*
 * Valuation request widget. Drop into any site builder that accepts a custom-code embed:
 *
 *   <div id="avm-widget"></div>
 *   <script src="https://YOUR-API/widget/valuation-widget.js" data-api="https://YOUR-API" defer></script>
 *
 * The request ID is generated once per form fill and kept in sessionStorage, so a double
 * click or a retry after a network error reaches the API as the same request and never
 * creates a second Pipedrive deal.
 */
(function () {
  var script = document.currentScript;
  var api = (script && script.dataset.api) || "";
  var mount = document.querySelector((script && script.dataset.target) || "#avm-widget");
  if (!mount) return;

  var css = "\n.avm{font-family:system-ui,sans-serif;max-width:460px;border:1px solid #c9d3da;border-radius:8px;padding:20px;background:#fff;color:#1d2733}" +
    ".avm h3{margin:0 0 12px;color:#1f3a5f}.avm label{display:block;font-size:13px;margin:10px 0 4px;color:#5a6470}" +
    ".avm input{width:100%;box-sizing:border-box;padding:8px;border:1px solid #c9d3da;border-radius:4px;font-size:14px}" +
    ".avm button{margin-top:16px;width:100%;padding:10px;border:0;border-radius:4px;background:#2a7f86;color:#fff;font-size:15px;cursor:pointer}" +
    ".avm button[disabled]{opacity:.6}.avm .out{margin-top:16px;padding:12px;border-radius:6px;background:#eaf2f3;font-size:14px;line-height:1.4}" +
    ".avm .range{font-size:22px;font-weight:600;color:#1f3a5f;display:block;margin-bottom:4px}.avm .err{background:#fbeaea}";
  var style = document.createElement("style");
  style.textContent = css;
  document.head.appendChild(style);

  mount.innerHTML =
    '<form class="avm" novalidate>' +
    "<h3>What is your property worth?</h3>" +
    '<label for="avm-address">Property address</label><input id="avm-address" name="address" list="avm-addresses" autocomplete="off" required>' +
    '<datalist id="avm-addresses"></datalist>' +
    '<label for="avm-name">Your name</label><input id="avm-name" name="contact_name" required>' +
    '<label for="avm-email">Email</label><input id="avm-email" name="email" type="email" required>' +
    '<label for="avm-phone">Phone</label><input id="avm-phone" name="phone">' +
    '<label for="avm-company">Company</label><input id="avm-company" name="company">' +
    '<button type="submit">Get an estimate</button><div class="out" hidden></div></form>';

  var form = mount.querySelector("form");
  var out = form.querySelector(".out");
  var button = form.querySelector("button");
  var list = form.querySelector("#avm-addresses");
  var timer = null;

  function requestId() {
    var id = sessionStorage.getItem("avm-request-id");
    if (!id) {
      id = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() :
        "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, function (c) {
          var r = Math.random() * 16 | 0; return (c === "x" ? r : (r & 3 | 8)).toString(16);
        });
      sessionStorage.setItem("avm-request-id", id);
    }
    return id;
  }

  function money(v) { return "$" + Math.round(v).toLocaleString("en-US"); }

  form.address.addEventListener("input", function () {
    clearTimeout(timer);
    var q = form.address.value.trim();
    if (q.length < 3) return;
    timer = setTimeout(function () {
      fetch(api + "/public/address-suggest?q=" + encodeURIComponent(q))
        .then(function (r) { return r.json(); })
        .then(function (d) {
          list.innerHTML = "";
          (d.items || []).forEach(function (a) { var o = document.createElement("option"); o.value = a; list.appendChild(o); });
        }).catch(function () {});
    }, 200);
  });

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    if (!form.reportValidity()) return;
    button.disabled = true;
    out.hidden = true;
    var body = {
      request_id: requestId(), address: form.address.value.trim(), contact_name: form.contact_name.value.trim(),
      email: form.email.value.trim(), phone: form.phone.value.trim(), company: form.company.value.trim()
    };
    fetch(api + "/public/estimate", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) })
      .then(function (r) {
        if (r.status === 429) throw new Error("Too many requests from this connection. Please try again in a minute.");
        if (!r.ok) throw new Error("Something went wrong. Please try again.");
        return r.json();
      })
      .then(function (d) {
        out.className = "out";
        out.innerHTML = d.status === "range"
          ? '<span class="range">' + money(d.low) + " to " + money(d.high) + "</span>" + d.message
          : d.message;
        out.hidden = false;
        sessionStorage.removeItem("avm-request-id");
      })
      .catch(function (e) { out.className = "out err"; out.textContent = e.message; out.hidden = false; })
      .finally(function () { button.disabled = false; });
  });
})();
