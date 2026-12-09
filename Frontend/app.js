"use strict";
class AletheiaDashboard {
    ws = null;
    isConnected = false;
    isEstop = false;
    isDrawMode = false;
    isMouseDown = false;
    // Live hardware state (populated strictly from backend)
    templateWaypoints = [];
    ledTrail = [];
    currentLed = null;
    currentTarget = null;
    rewardHistory = [];
    // DOM References
    overlayCanvas = document.getElementById("overlay-canvas");
    overlayCtx = this.overlayCanvas.getContext("2d");
    chartCanvas = document.getElementById("reward-chart");
    chartCtx = this.chartCanvas.getContext("2d");
    mjpegImg = document.getElementById("mjpeg-stream");
    streamPlaceholder = document.getElementById("stream-placeholder");
    constructor() {
        this.bindEvents();
        this.renderOverlay();
        this.renderChart();
    }
    getBaseUrl() {
        const input = document.getElementById("server-url");
        return input.value.trim().replace(/\/+$/, "");
    }
    getToken() {
        const input = document.getElementById("auth-token");
        return input.value.trim();
    }
    bindEvents() {
        document.getElementById("btn-connect")?.addEventListener("click", () => this.connect());
        document.getElementById("btn-disconnect")?.addEventListener("click", () => this.disconnect());
        document.getElementById("btn-estop")?.addEventListener("click", () => this.triggerEstop());
        document.getElementById("btn-estop-reset")?.addEventListener("click", () => this.resetEstop());
        // Drawer toggle
        document.getElementById("btn-contract")?.addEventListener("click", () => {
            document.getElementById("contract-drawer")?.classList.toggle("hidden");
        });
        document.getElementById("btn-close-contract")?.addEventListener("click", () => {
            document.getElementById("contract-drawer")?.classList.add("hidden");
        });
        // RL loop controls
        document.getElementById("btn-train-start")?.addEventListener("click", () => {
            this.sendWs({ type: "training", action: "start" });
        });
        document.getElementById("btn-train-pause")?.addEventListener("click", () => {
            this.sendWs({ type: "training", action: "pause" });
        });
        document.getElementById("btn-train-reset")?.addEventListener("click", () => {
            this.ledTrail = [];
            this.rewardHistory = [];
            this.renderOverlay();
            this.renderChart();
            this.sendWs({ type: "training", action: "reset_weights" });
        });
        const epsSlider = document.getElementById("epsilon-slider");
        epsSlider?.addEventListener("input", () => {
            const val = parseFloat(epsSlider.value);
            document.getElementById("epsilon-val").textContent = val.toFixed(2);
            this.sendWs({ type: "epsilon", value: val });
        });
        // Weights Import / Export
        const fileInput = document.getElementById("file-weights");
        fileInput?.addEventListener("change", () => this.handleWeightImport(fileInput));
        document.getElementById("btn-export-weights")?.addEventListener("click", () => this.handleWeightExport());
        // Target Template Controls
        const presetSelect = document.getElementById("preset-select");
        presetSelect?.addEventListener("change", () => this.loadPreset(presetSelect.value));
        const drawBtn = document.getElementById("btn-draw-mode");
        drawBtn?.addEventListener("click", () => {
            this.isDrawMode = !this.isDrawMode;
            drawBtn.textContent = this.isDrawMode ? "DRAW: ON" : "DRAW: OFF";
            drawBtn.classList.toggle("active", this.isDrawMode);
        });
        document.getElementById("btn-clear-canvas")?.addEventListener("click", () => {
            this.templateWaypoints = [];
            this.ledTrail = [];
            this.renderOverlay();
        });
        document.getElementById("btn-push-template")?.addEventListener("click", () => {
            if (this.templateWaypoints.length === 0)
                return;
            this.sendWs({ type: "template", points: this.templateWaypoints });
            this.appendLog(`TEMPLATE PUSHED (${this.templateWaypoints.length} pts)`, true);
        });
        // Freehand canvas drawing
        this.overlayCanvas.addEventListener("mousedown", (e) => {
            if (!this.isDrawMode)
                return;
            this.isMouseDown = true;
            this.templateWaypoints = [this.canvasToNormalized(e)];
            this.renderOverlay();
        });
        this.overlayCanvas.addEventListener("mousemove", (e) => {
            if (!this.isDrawMode || !this.isMouseDown)
                return;
            this.templateWaypoints.push(this.canvasToNormalized(e));
            this.renderOverlay();
        });
        window.addEventListener("mouseup", () => {
            this.isMouseDown = false;
        });
        // Manual Jog Buttons
        document.querySelectorAll(".jog-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                const motor = Number(btn.dataset.motor);
                const dir = Number(btn.dataset.dir);
                const stepSize = Number(document.getElementById("jog-steps").value);
                this.sendJog(motor, dir * stepSize);
            });
        });
        document.getElementById("btn-home")?.addEventListener("click", () => {
            this.sendWs({ type: "home" });
        });
        document.getElementById("btn-clear-log")?.addEventListener("click", () => {
            document.getElementById("uart-log").innerHTML = "";
        });
    }
    connect() {
        const baseUrl = this.getBaseUrl();
        const token = this.getToken();
        const wsProtocol = baseUrl.startsWith("https") ? "wss" : "ws";
        const host = baseUrl.replace(/^https?:\/\//, "");
        const wsUrl = `${wsProtocol}://${host}/ws?token=${encodeURIComponent(token)}`;
        this.ws = new WebSocket(wsUrl);
        this.ws.onopen = () => {
            this.isConnected = true;
            this.updateConnectionUi(true);
            this.mjpegImg.src = `${baseUrl}/stream?token=${encodeURIComponent(token)}`;
            this.mjpegImg.classList.remove("hidden");
            this.streamPlaceholder.classList.add("hidden");
            this.appendLog("WS HANDSHAKE AUTHENTICATED", true);
        };
        this.ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                this.handleTelemetry(data);
            }
            catch {
                this.appendLog("INVALID JSON FRAME", false);
            }
        };
        this.ws.onclose = () => {
            this.isConnected = false;
            this.updateConnectionUi(false);
            this.mjpegImg.src = "";
            this.mjpegImg.classList.add("hidden");
            this.streamPlaceholder.classList.remove("hidden");
            this.appendLog("WS DISCONNECTED", false);
        };
    }
    disconnect() {
        this.ws?.close();
        this.ws = null;
    }
    updateConnectionUi(connected) {
        const wsBadge = document.getElementById("badge-ws");
        wsBadge.textContent = connected ? "WS: ONLINE" : "WS: OFFLINE";
        wsBadge.className = `badge ${connected ? "badge-online" : "badge-offline"}`;
        document.getElementById("btn-connect").disabled = connected;
        document.getElementById("btn-disconnect").disabled = !connected;
        const controlIds = [
            "btn-train-start",
            "btn-train-pause",
            "btn-train-reset",
            "epsilon-slider",
            "btn-export-weights",
            "btn-home",
        ];
        controlIds.forEach((id) => {
            document.getElementById(id).disabled = !connected || this.isEstop;
        });
        document.querySelectorAll(".jog-btn").forEach((btn) => {
            btn.disabled = !connected || this.isEstop;
        });
    }
    sendWs(payload) {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN)
            return;
        this.ws.send(JSON.stringify(payload));
    }
    handleTelemetry(frame) {
        if (frame.estop !== undefined) {
            this.setEstopState(frame.estop);
        }
        if (frame.type !== "telemetry")
            return;
        if (frame.epoch !== undefined) {
            document.getElementById("kpi-epoch").textContent = String(frame.epoch);
        }
        if (frame.step !== undefined) {
            document.getElementById("kpi-step").textContent = String(frame.step);
        }
        if (frame.reward !== undefined) {
            document.getElementById("kpi-reward").textContent = frame.reward.toFixed(2);
            this.rewardHistory.push(frame.reward);
            if (this.rewardHistory.length > 120)
                this.rewardHistory.shift();
            this.renderChart();
        }
        if (frame.reward_delta !== undefined && frame.reward_delta > 0) {
            const vp = document.getElementById("viewport-panel");
            vp.classList.add("reward-flash");
            setTimeout(() => vp.classList.remove("reward-flash"), 140);
        }
        if (frame.epsilon !== undefined) {
            document.getElementById("kpi-epsilon").textContent = frame.epsilon.toFixed(2);
        }
        if (frame.running !== undefined) {
            document.getElementById("agent-state").textContent = frame.running ? "TRAINING ACTIVE" : "PAUSED";
        }
        if (frame.joints) {
            document.getElementById("joint-pos").textContent = `M1: ${frame.joints.m1} | M2: ${frame.joints.m2}`;
        }
        if (frame.led) {
            this.currentLed = frame.led;
            document.getElementById("coord-led").textContent = frame.led.detected
                ? `LED: (${frame.led.x.toFixed(3)}, ${frame.led.y.toFixed(3)})`
                : "LED: LOST";
            if (frame.led.detected) {
                this.ledTrail.push({ x: frame.led.x, y: frame.led.y });
                if (this.ledTrail.length > 350)
                    this.ledTrail.shift();
            }
        }
        if (frame.target) {
            this.currentTarget = frame.target;
            document.getElementById("coord-target").textContent = `TARGET: (${frame.target.x.toFixed(3)}, ${frame.target.y.toFixed(3)})`;
        }
        if (frame.uart) {
            const uartBadge = document.getElementById("badge-uart");
            uartBadge.textContent = frame.uart.ack ? "UART: 0x06 ACK" : "UART: NO ACK";
            uartBadge.className = `badge ${frame.uart.ack ? "badge-online" : "badge-warn"}`;
            document.getElementById("uart-last-hex").textContent = `LAST PKT: ${frame.uart.hex}`;
            this.appendLog(frame.uart.hex, frame.uart.ack);
        }
        this.renderOverlay();
    }
    async sendJog(motor, steps) {
        if (this.isEstop)
            return;
        try {
            const res = await fetch(`${this.getBaseUrl()}/api/jog`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    Authorization: `Bearer ${this.getToken()}`,
                },
                body: JSON.stringify({ motor, steps }),
            });
            if (!res.ok) {
                this.appendLog(`JOG REJECTED (${res.status})`, false);
            }
        }
        catch {
            this.appendLog("JOG NETWORK ERROR", false);
        }
    }
    async triggerEstop() {
        this.setEstopState(true);
        this.sendWs({ type: "estop" });
        try {
            await fetch(`${this.getBaseUrl()}/api/estop`, {
                method: "POST",
                headers: { Authorization: `Bearer ${this.getToken()}` },
            });
        }
        catch {
            // WS channel already sent
        }
    }
    async resetEstop() {
        try {
            const res = await fetch(`${this.getBaseUrl()}/api/estop/reset`, {
                method: "POST",
                headers: { Authorization: `Bearer ${this.getToken()}` },
            });
            if (res.ok) {
                this.setEstopState(false);
            }
        }
        catch {
            this.appendLog("E-STOP RESET FAILED", false);
        }
    }
    setEstopState(engaged) {
        this.isEstop = engaged;
        document.getElementById("estop-overlay")?.classList.toggle("hidden", !engaged);
        this.updateConnectionUi(this.isConnected);
    }
    validateWeights(data) {
        if (typeof data !== "object" || data === null || Array.isArray(data))
            return false;
        const entries = Object.entries(data);
        if (entries.length === 0)
            return false;
        for (const [, tensor] of entries) {
            if (!Array.isArray(tensor) || tensor.length === 0)
                return false;
            const flat = tensor.flat(Infinity);
            if (flat.length === 0)
                return false;
            for (const val of flat) {
                if (typeof val !== "number" || !Number.isFinite(val)) {
                    return false;
                }
            }
        }
        return true;
    }
    async handleWeightImport(input) {
        const file = input.files?.[0];
        if (!file)
            return;
        try {
            const text = await file.text();
            const parsed = JSON.parse(text);
            if (!this.validateWeights(parsed)) {
                this.appendLog("WEIGHT VALIDATION FAILED (NaN/Shape)", false);
                return;
            }
            const res = await fetch(`${this.getBaseUrl()}/api/weights/import`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    Authorization: `Bearer ${this.getToken()}`,
                },
                body: JSON.stringify({ weights: parsed }),
            });
            this.appendLog(res.ok ? "WEIGHTS IMPORTED" : `IMPORT FAILED (${res.status})`, res.ok);
        }
        catch {
            this.appendLog("INVALID WEIGHT JSON FILE", false);
        }
        finally {
            input.value = "";
        }
    }
    async handleWeightExport() {
        try {
            const res = await fetch(`${this.getBaseUrl()}/api/weights/export`, {
                headers: { Authorization: `Bearer ${this.getToken()}` },
            });
            if (!res.ok)
                return;
            const blob = await res.blob();
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `aletheia_weights_${Date.now()}.json`;
            a.click();
            URL.revokeObjectURL(url);
        }
        catch {
            this.appendLog("WEIGHT EXPORT ERROR", false);
        }
    }
    loadPreset(name) {
        if (name === "L") {
            this.templateWaypoints = [
                { x: 0.35, y: 0.2 },
                { x: 0.35, y: 0.75 },
                { x: 0.7, y: 0.75 },
            ];
        }
        else if (name === "square") {
            this.templateWaypoints = [
                { x: 0.3, y: 0.3 },
                { x: 0.7, y: 0.3 },
                { x: 0.7, y: 0.7 },
                { x: 0.3, y: 0.7 },
                { x: 0.3, y: 0.3 },
            ];
        }
        else if (name === "circle") {
            this.templateWaypoints = Array.from({ length: 37 }, (_, i) => {
                const theta = (i / 36) * Math.PI * 2;
                return { x: 0.5 + 0.25 * Math.cos(theta), y: 0.5 + 0.25 * Math.sin(theta) };
            });
        }
        else {
            this.templateWaypoints = [];
        }
        this.renderOverlay();
    }
    canvasToNormalized(e) {
        const rect = this.overlayCanvas.getBoundingClientRect();
        return {
            x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
            y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
        };
    }
    renderOverlay() {
        const { width, height } = this.overlayCanvas;
        const ctx = this.overlayCtx;
        ctx.clearRect(0, 0, width, height);
        // Subtle Cartesian grid
        ctx.strokeStyle = "rgba(107, 123, 156, 0.14)";
        ctx.lineWidth = 1;
        for (let i = 1; i < 8; i++) {
            ctx.beginPath();
            ctx.moveTo((width / 8) * i, 0);
            ctx.lineTo((width / 8) * i, height);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(0, (height / 8) * i);
            ctx.lineTo(width, (height / 8) * i);
            ctx.stroke();
        }
        // Ghosted Target Template
        if (this.templateWaypoints.length > 1) {
            ctx.strokeStyle = "rgba(212, 175, 55, 0.55)";
            ctx.lineWidth = 4;
            ctx.setLineDash([8, 6]);
            ctx.beginPath();
            this.templateWaypoints.forEach((pt, idx) => {
                const px = pt.x * width;
                const py = pt.y * height;
                if (idx === 0)
                    ctx.moveTo(px, py);
                else
                    ctx.lineTo(px, py);
            });
            ctx.stroke();
            ctx.setLineDash([]);
        }
        // Digital Ink LED Trail
        if (this.ledTrail.length > 1) {
            ctx.strokeStyle = "#d4af37";
            ctx.lineWidth = 2;
            ctx.beginPath();
            this.ledTrail.forEach((pt, idx) => {
                const px = pt.x * width;
                const py = pt.y * height;
                if (idx === 0)
                    ctx.moveTo(px, py);
                else
                    ctx.lineTo(px, py);
            });
            ctx.stroke();
        }
        // Active Target Point
        if (this.currentTarget) {
            const tx = this.currentTarget.x * width;
            const ty = this.currentTarget.y * height;
            ctx.strokeStyle = "#6b7b9c";
            ctx.lineWidth = 1.5;
            ctx.strokeRect(tx - 8, ty - 8, 16, 16);
        }
        // OpenCV Detected LED Reticle
        if (this.currentLed?.detected) {
            const lx = this.currentLed.x * width;
            const ly = this.currentLed.y * height;
            ctx.strokeStyle = "#2ea043";
            ctx.lineWidth = 2;
            ctx.strokeRect(lx - 12, ly - 12, 24, 24);
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(lx, ly, 3, 0, Math.PI * 2);
            ctx.fill();
        }
    }
    renderChart() {
        const { width, height } = this.chartCanvas;
        const ctx = this.chartCtx;
        ctx.clearRect(0, 0, width, height);
        if (this.rewardHistory.length < 2)
            return;
        const min = Math.min(...this.rewardHistory);
        const max = Math.max(...this.rewardHistory);
        const span = max - min || 1;
        ctx.strokeStyle = "#d4af37";
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        this.rewardHistory.forEach((val, idx) => {
            const x = (idx / (this.rewardHistory.length - 1)) * (width - 16) + 8;
            const y = height - 10 - ((val - min) / span) * (height - 20);
            if (idx === 0)
                ctx.moveTo(x, y);
            else
                ctx.lineTo(x, y);
        });
        ctx.stroke();
    }
    appendLog(message, ok) {
        const log = document.getElementById("uart-log");
        const row = document.createElement("div");
        row.className = "log-entry";
        const ts = new Date().toISOString().split("T")[1].slice(0, 8);
        row.innerHTML = `<span class="muted">${ts}</span><span class="${ok ? "log-ack" : "log-err"}">${message}</span>`;
        log.prepend(row);
        if (log.children.length > 60) {
            log.lastElementChild?.remove();
        }
    }
}
window.addEventListener("DOMContentLoaded", () => {
    new AletheiaDashboard();
});
