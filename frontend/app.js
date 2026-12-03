const API_BASE = "http://127.0.0.1:5000";

const form = document.getElementById("creditForm");
const results = document.getElementById("results");
const errorBox = document.getElementById("errorBox");
const explanationsEl = document.getElementById("explanations");
const recommendationsEl = document.getElementById("recommendations");
const interactionsEl = document.getElementById("interactions");
const interactionSection = document.getElementById("interactionSection");
const submitBtn = document.getElementById("submitBtn");
const submitText = document.getElementById("submitText");
const spinner = document.getElementById("spinner");
const apiStatus = document.getElementById("apiStatus");
const decisionCard = document.getElementById("decisionCard");
const decisionText = document.getElementById("decisionText");
const shapSection = document.getElementById("shapSection");
const shapPlot = document.getElementById("shapPlot");
function escapeHtml(value) {
    return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

async function checkApi() {
    try {
        const response = await fetch(`${API_BASE}/api/health`);
        if (!response.ok) throw new Error();
        apiStatus.textContent = "API connected";
        apiStatus.style.color = "#6ce9a6";
    } catch {
        apiStatus.textContent = "API offline";
        apiStatus.style.color = "#fda29b";
    }
}

function formDataToObject() {
    const data = new FormData(form);
    const payload = {};

    for (const [key, value] of data.entries()) {
        payload[key] = value;
    }

    return payload;
}

function renderExplanations(items) {
    if (!items || items.length === 0) {
        explanationsEl.innerHTML = `
            <div class="card">
                <p class="card-message">
                    No taxonomy explanation was returned for the influential factors.
                </p>
            </div>`;
        return;
    }

    explanationsEl.innerHTML = items.map(item => `
        <article class="card">
            <div class="card-top">
                <span class="card-category">${escapeHtml(item.category)}</span>
                <span class="reason-code">${escapeHtml(item.reason_code)}</span>
            </div>
            <h3 class="card-feature">${escapeHtml(item.feature.replaceAll("_", " "))}</h3>
            <p class="card-message">${escapeHtml(item.message)}</p>
        </article>
    `).join("");
}

function renderRecommendations(items) {
    recommendationsEl.innerHTML = (items || []).map((item, index) => `
        <div class="action">
            <div class="action-number">${index + 1}</div>
            <div>${escapeHtml(item)}</div>
        </div>
    `).join("");
}

function renderInteractions(items) {
    if (!items || items.length === 0) {
        interactionSection.classList.add("hidden");
        return;
    }

    interactionSection.classList.remove("hidden");

    interactionsEl.innerHTML = items.map((item, index) => `
        <div class="action">
            <div class="action-number">${index + 1}</div>
            <div>
                <strong>${escapeHtml((item.features || []).join(" + "))}</strong><br>
                ${escapeHtml(item.action)}
            </div>
        </div>
    `).join("");
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    errorBox.classList.add("hidden");
    results.classList.add("hidden");
    shapSection.classList.add("hidden");
    shapPlot.src = "";

    submitBtn.disabled = true;
    submitText.textContent = "Analyzing...";
    spinner.classList.remove("hidden");

    try {
        const payload = formDataToObject();

        const response = await fetch(`${API_BASE}/api/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Prediction failed.");
        }
        decisionText.textContent=data.decision;
        decisionCard.className = "decision-card";

if (data.decision === "Accepted") {
    decisionCard.classList.add("accepted");
}
else if (data.decision === "Rejected") {
    decisionCard.classList.add("rejected");
}
else {
    decisionCard.classList.add("manual-review");
}

        renderExplanations(data.explanations);
        renderRecommendations(data.recommendations);
        renderInteractions(data.interaction_actions);
        if (data.shap_plot_url) {
    shapPlot.src = `${API_BASE}${data.shap_plot_url}`;
    shapSection.classList.remove("hidden");
}

        results.classList.remove("hidden");
        results.scrollIntoView({ behavior: "smooth", block: "start" });

    } catch (error) {
        errorBox.textContent = error.message;
        errorBox.classList.remove("hidden");
    } finally {
        submitBtn.disabled = false;
        submitText.textContent = "Analyze profile";
        spinner.classList.add("hidden");
    }
});

checkApi();
