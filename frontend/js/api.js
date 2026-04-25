const API_BASE = "http://localhost:8100";

async function fetchDatasets() {
    const response = await fetch(`${API_BASE}/datasets`);
    if (!response.ok) {
        throw new Error("Unable to fetch dataset list.");
    }
    const data = await response.json();
    return data.datasets || [];
}

async function loadDataset(datasetId) {
    const response = await fetch(`${API_BASE}/datasets/load`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_id: datasetId }),
    });
    if (!response.ok) {
        const text = await response.text();
        throw new Error(text || "Failed to load dataset.");
    }
    return response.json();
}

async function streamChat(sessionId, datasetId, question, callbacks) {
    const response = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, dataset_id: datasetId, question }),
    });

    if (!response.ok) {
        const body = await response.text();
        throw new Error(body || "Chat request failed.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
            const eventText = buffer.slice(0, boundary).trim();
            buffer = buffer.slice(boundary + 2);
            boundary = buffer.indexOf("\n\n");

            const lines = eventText.split(/\r?\n/);
            for (const line of lines) {
                if (!line.startsWith("data:")) continue;
                const payload = JSON.parse(line.slice(5).trim());
                if (payload.type === "token" && callbacks.onToken) {
                    callbacks.onToken(payload.content);
                }
                if (payload.type === "meta" && callbacks.onMeta) {
                    callbacks.onMeta(payload);
                }
                if (payload.type === "error" && callbacks.onError) {
                    callbacks.onError(new Error(payload.content));
                }
                if (payload.type === "done" && callbacks.onDone) {
                    callbacks.onDone();
                }
            }
        }
    }
}

export { fetchDatasets, loadDataset, streamChat };
