function addMessage(content, role = "bot") {
    const messages = document.getElementById("messages");
    const bubble = document.createElement("div");
    bubble.className = `message ${role}`;
    
    if (role === "bot" && window.marked && window.DOMPurify) {
        bubble.innerHTML = DOMPurify.sanitize(marked.parse(content, { breaks: true }));
    } else {
        bubble.textContent = content;
    }
    
    messages.appendChild(bubble);
    messages.scrollTop = messages.scrollHeight;
    return bubble;
}

function updateMessage(bubble, content) {
    if (bubble.classList.contains("bot") && window.marked && window.DOMPurify) {
        bubble.innerHTML = DOMPurify.sanitize(marked.parse(content, { breaks: true }));
    } else {
        bubble.textContent = content;
    }
    const messages = document.getElementById("messages");
    messages.scrollTop = messages.scrollHeight;
}

function setStatus(text, type = "info") {
    const status = document.getElementById("status");
    status.textContent = text;
    status.className = `status ${type}`;
}

function setLoading(isLoading) {
    const input = document.getElementById("message-input");
    const button = document.querySelector("#message-form button");
    input.disabled = isLoading;
    button.disabled = isLoading;
}

function clearInput() {
    const input = document.getElementById("message-input");
    input.value = "";
    input.focus();
}

export { addMessage, updateMessage, setStatus, setLoading, clearInput };
