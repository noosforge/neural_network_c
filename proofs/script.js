const chapters = [
  "01_intro.html",
  "02_derivative.html",
  "03_loss.html",
  "04_chain.html",
  "05_descent.html",
  "06_momentum.html",
  "07_vectors.html",
  "08_matrices.html",
  "09_binomial.html",
  "10_exponential.html",
  "11_relu.html",
  "12_softmax.html",
  "13_cross_entropy.html",
  "14_backprop.html",
  "15_roadmap.html",
];

async function loadChapters() {
  const container = document.getElementById("content-container");
  container.innerHTML = ""; // clear loading message

  for (let i = 0; i < chapters.length; i++) {
    try {
      const response = await fetch("chapters/" + chapters[i]);
      if (!response.ok) throw new Error("File not found");
      const html = await response.text();
      container.innerHTML += html;
    } catch (error) {
      container.innerHTML += `<p style="color:red">Error loading ${chapters[i]}. Are you running a local server?</p>`;
    }
  }

  // Re-run MathJax to render the newly loaded math
  if (window.MathJax) {
    MathJax.typesetPromise();
  }

  // Initialize the roadmap checkboxes
  initRoadmap();
}

function initRoadmap() {
  const checkboxes = document.querySelectorAll(".task input");
  const progressText = document.getElementById("progress-text");
  const progressFill = document.getElementById("progress-fill");

  if (!progressText || !progressFill) return;

  function updateProgress() {
    let completed = 0;
    checkboxes.forEach((checkbox, index) => {
      const saved = localStorage.getItem("nn-math-topic-" + index);
      checkbox.checked = saved === "true";
      if (checkbox.checked) completed++;
      checkbox.closest(".task").classList.toggle("done", checkbox.checked);
    });
    const total = checkboxes.length;
    const percentage = total === 0 ? 0 : (completed / total) * 100;
    progressText.textContent = completed + " of " + total + " topics completed";
    progressFill.style.width = percentage + "%";
  }

  checkboxes.forEach((checkbox, index) => {
    checkbox.addEventListener("change", () => {
      localStorage.setItem("nn-math-topic-" + index, checkbox.checked);
      updateProgress();
    });
  });

  updateProgress();
}

document.addEventListener("DOMContentLoaded", loadChapters);
