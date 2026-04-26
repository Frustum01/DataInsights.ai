function createSessionId() {
    return `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function getDatasetSelect() {
    return document.getElementById("dataset-select");
}

function populateDatasets(datasets) {
    const select = getDatasetSelect();
    select.innerHTML = "";
    datasets.forEach((name) => {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = name;
        select.appendChild(option);
    });
}

function getSelectedDataset() {
    return getDatasetSelect().value;
}

export { createSessionId, populateDatasets, getSelectedDataset };
