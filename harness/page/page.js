(function () {
  "use strict";

  var feedback = document.getElementById("form-feedback");
  var form = document.getElementById("demo-form");
  var actionCount = 0;

  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) return;
    var button = target.closest("button");
    if (!button) return;
    if (button.getAttribute("data-testid") === "btn-action-a") {
      actionCount += 1;
      if (feedback) feedback.textContent = "Action A clicked (" + actionCount + ")";
    }
  });

  if (form) {
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      if (feedback) feedback.textContent = "Form submitted";
    });
  }
})();
