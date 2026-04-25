import { fetchDatasets, loadDataset, streamChat } from "./api.js";
import { createSessionId, populateDatasets, getSelectedDataset } from "./session.js";
import { addMessage, updateMessage, setStatus, setLoading, clearInput } from "./ui.js";

const sessionId = createSessionId();
let currentDatasetId = null;

async function init() {
    try {
        const datasets = await fetchDatasets();
        populateDatasets(datasets);
        if (datasets.length === 0) {
            setStatus("No datasets found in backend. Upload CSV files to /uploads/.", "warning");
        } else {
            currentDatasetId = datasets[0];
            await loadSelectedDataset(currentDatasetId);
        }
    } catch (error) {
        setStatus(`Backend unavailable: ${error.message}`, "error");
    }
    setupForm();
    setupDatasetChange();
}

function setupDatasetChange() {
    const select = document.getElementById("dataset-select");
    select.addEventListener("change", async () => {
        const datasetId = getSelectedDataset();
        if (datasetId) {
            await loadSelectedDataset(datasetId);
        }
    });
}

async function loadSelectedDataset(datasetId) {
    setStatus(`Loading dataset '${datasetId}'...`);
    try {
        const data = await loadDataset(datasetId);
        currentDatasetId = datasetId;
        const info = data.dataset;
        const datasetInfo = document.getElementById("dataset-info");
        datasetInfo.textContent = `${info.total_rows.toLocaleString()} rows · ${info.total_cols.toLocaleString()} columns`;
        setStatus(`Dataset loaded: ${datasetId}`, "success");
    } catch (error) {
        setStatus(`Dataset load failed: ${error.message}`, "error");
    }
}

function setupForm() {
    const form = document.getElementById("message-form");
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const input = document.getElementById("message-input");
        const question = input.value.trim();
        if (!question) return;
        if (!currentDatasetId) {
            setStatus("Please select a dataset before asking a question.", "warning");
            return;
        }

        addMessage(question, "user");
        clearInput();
        setLoading(true);
        setStatus("Waiting for answer...");

        const botBubble = addMessage("", "bot");
        let fullAnswer = "";

        try {
            await streamChat(sessionId, currentDatasetId, question, {
                onMeta: (meta) => {
                    if (meta.intent) {
                        setStatus(`Intent: ${meta.intent} · sql: ${meta.sql || "none"}`);
                    }
                },
                onToken: (token) => {
                    fullAnswer += token;
                    updateMessage(botBubble, fullAnswer);
                },
                onError: (error) => {
                    updateMessage(botBubble, `Error: ${error.message}`);
                    setStatus(error.message, "error");
                },
                onDone: () => {
                    setStatus("Answer completed.", "success");
                },
            });
        } catch (error) {
            updateMessage(botBubble, "Unable to connect to backend. See console for details.");
            setStatus(error.message, "error");
            console.error(error);
        } finally {
            setLoading(false);
        }
    });
}

window.addEventListener("DOMContentLoaded", init);
