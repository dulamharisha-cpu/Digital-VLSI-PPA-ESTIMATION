const API = "";

const categorySelect = document.getElementById("category");
const circuitSelect = document.getElementById("circuit");
const predictBtn = document.getElementById("predictBtn");

const powerElement = document.getElementById("power");
const delayElement = document.getElementById("delay");
const areaElement = document.getElementById("area");

const resultsSection = document.getElementById("resultsSection");
const statusMessage = document.getElementById("statusMessage");
const dataNote = document.getElementById("dataNote");

const aiStatus = document.getElementById("aiStatus");
const questionInput = document.getElementById("question");
const askBtn = document.getElementById("askBtn");
const aiAnswer = document.getElementById("aiAnswer");

let latestPrediction = null;
let selectedCircuit = "";

async function apiRequest(url, options = {}) {
    const response = await fetch(API + url, options);
    const data = await response.json();

    if (!response.ok) {
        throw new Error(data.error || "API request failed");
    }

    return data;
}


// LOAD CATEGORIES
async function loadCategories() {
    try {
        const data = await apiRequest("/api/categories");

        categorySelect.innerHTML =
            '<option value="">Select Category</option>';

        data.categories.forEach(category => {
            const option = document.createElement("option");
            option.value = category;
            option.textContent = category;
            categorySelect.appendChild(option);
        });

    } catch (error) {
        statusMessage.textContent =
            "Category loading error: " + error.message;
    }
}


// LOAD CIRCUITS
async function loadCircuits() {
    const category = categorySelect.value;

    circuitSelect.disabled = true;
    circuitSelect.innerHTML =
        '<option value="">Loading circuits...</option>';

    latestPrediction = null;
    selectedCircuit = "";
    resultsSection.hidden = true;

    aiAnswer.textContent =
        "PPA prediction tarvatha AI explanation ikkada vastundi.";

    if (!category) {
        circuitSelect.innerHTML =
            '<option value="">Select category first</option>';
        return;
    }

    try {
        const data = await apiRequest(
            "/api/circuits?category=" +
            encodeURIComponent(category)
        );

        circuitSelect.innerHTML =
            '<option value="">Select Circuit</option>';

        data.circuits.forEach(circuit => {
            const option = document.createElement("option");
            option.value = circuit;
            option.textContent = circuit;
            circuitSelect.appendChild(option);
        });

        circuitSelect.disabled = false;

    } catch (error) {
        circuitSelect.innerHTML =
            '<option value="">Unable to load circuits</option>';

        statusMessage.textContent = error.message;
    }
}


// AUTOMATIC GEMINI EXPLANATION
async function generateAutomaticExplanation() {

    aiStatus.textContent = "Gemini AI is generating explanation...";
    aiAnswer.textContent =
        "Please wait. Analyzing Power, Delay and Area...";

    try {
        const data = await apiRequest("/api/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                circuit_name: selectedCircuit,
                question: "Automatically explain the PPA prediction. Explain the predicted Power, Delay and Area values, what they mean for this circuit, and suggest practical ways to optimize them.",
                results: latestPrediction
            })
        });

        aiAnswer.textContent = data.answer;
        aiStatus.textContent = "Gemini AI explanation completed.";

    } catch (error) {
        aiStatus.textContent = "Gemini AI connection failed.";
        aiAnswer.textContent =
            "AI explanation error: " + error.message +
            "\nPlease check Gemini API configuration and Flask terminal.";
    }
}


// PPA PREDICTION
async function predictPPA() {

    const circuitName = circuitSelect.value;

    if (!circuitName) {
        statusMessage.textContent = "Please select a circuit.";
        return;
    }

    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";

    statusMessage.textContent = "Calculating PPA values...";

    resultsSection.hidden = true;

    try {
        const data = await apiRequest("/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                circuit_name: circuitName
            })
        });

        const results = data.results;

        powerElement.textContent =
            Number(results.Power_mW).toFixed(6);

        delayElement.textContent =
            Number(results.Delay_ns).toFixed(6);

        areaElement.textContent =
            Number(results.Area_um2).toFixed(6);

        dataNote.textContent =
            data.data_note || "ML-based estimated results.";

        resultsSection.hidden = false;

        selectedCircuit = circuitName;
        latestPrediction = results;

        statusMessage.textContent =
            "PPA prediction completed successfully!";

        // Automatically generate AI explanation
        await generateAutomaticExplanation();

    } catch (error) {
        statusMessage.textContent =
            "Prediction error: " + error.message;

    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict PPA";
    }
}


// CHECK GEMINI STATUS
async function checkGeminiStatus() {
    try {
        const data = await apiRequest("/api/gemini/status");

        aiStatus.textContent = data.available
            ? "Gemini AI is configured."
            : "Gemini API key is not configured.";

    } catch (error) {
        aiStatus.textContent =
            "Unable to check Gemini connection: " + error.message;
    }
}


// OPTIONAL FOLLOW-UP QUESTIONS
async function askGemini() {

    const question = questionInput.value.trim();

    if (!question) {
        aiAnswer.textContent = "Please enter your question.";
        return;
    }

    if (!latestPrediction || !selectedCircuit) {
        aiAnswer.textContent =
            "Please predict a circuit first.";
        return;
    }

    askBtn.disabled = true;
    askBtn.textContent = "Gemini is thinking...";

    aiAnswer.textContent = "Generating response...";

    try {
        const data = await apiRequest("/api/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                circuit_name: selectedCircuit,
                question: question,
                results: latestPrediction
            })
        });

        aiAnswer.textContent = data.answer;

    } catch (error) {
        aiAnswer.textContent =
            "Gemini error: " + error.message;

    } finally {
        askBtn.disabled = false;
        askBtn.textContent = "Ask Gemini AI";
    }
}


// EVENT LISTENERS
categorySelect.addEventListener("change", loadCircuits);
predictBtn.addEventListener("click", predictPPA);
askBtn.addEventListener("click", askGemini);


// INITIALIZE
document.addEventListener("DOMContentLoaded", async () => {
    await loadCategories();
    await checkGeminiStatus();
});
