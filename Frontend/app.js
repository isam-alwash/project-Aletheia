"use strict";
class AletheiaDashboard {
    ws = null;
    isConnected = false;
    isEstop = false;
    isDrawMode = false;
    isPointerDown = false;
    // WebRTC Phone / Lenovo D33 Camera state
    mediaStream = null;
    cameraFacing = "environment";
    selectedDeviceId = "";
    frameTimer = null;
    captureCanvas;
    captureCtx;
    // Live hardware & vision state (populated strictly from backend)
    templateWaypoints = [];
    ledTrail = [];
    demoTrail = [];
    currentLed = null;
    currentDemo = null;
    currentTarget = null;
    rewardHistory = [];
    errorHistory = [];
    // DOM References
    videoEl = document.getElementById("camera-video");
    camPlaceholder = document.getElementById("camera-placeholder");
    camOverlay = document.getElementById("camera-overlay");
    camOverlayCtx = this.camOverlay.getContext("2d");
    pathCanvas = document.getElementById("path-canvas");
    pathCtx = this.pathCanvas.getContext("2d");
    curvesCanvas = document.getElementById("curves-canvas");
    curvesCtx = this.curvesCanvas.getContext("2d");
    constructor() {
        this.captureCanvas = document.createElement("canvas");
        this.captureCanvas.width = 320;
        this.captureCanvas.height = 240;
        this.captureCtx = this.captureCanvas.getContext("2d");
        const serverInput = document.getElementById("server-url");
        if (window.location.protocol.startsWith("http")) {
            serverInput.value = window.location.origin;
        }
        this.bindEvents();
        this.renderCameraOverlay();
        this.renderPathCanvas();
        this.renderCurves();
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
        document.getElementById("btn-bridge-reconnect")?.addEventListener("click", () => this.reconnectBridge());
        document.getElementById("btn-estop")?.addEventListener("click", () => this.triggerEstop());
        document.getElementById("btn-estop-reset")?.addEventListener("click", () => this.resetEstop());
        // Drawer toggle
        document.getElementById("btn-contract")?.addEventListener("click", () => {
            document.getElementById("contract-drawer")?.classList.toggle("hidden");
        });
        document.getElementById("btn-close-contract")?.addEventListener("click", () => {
            document.getElementById("contract-drawer")?.classList.add("hidden");
        });
        // WebRTC Camera Controls
        document.getElementById("btn-cam-toggle")?.addEventListener("click", () => {
            if (this.mediaStream)
                this.stopCamera();
            else
                void this.startCamera();
        });
        document.getElementById("btn-cam-flip")?.addEventListener("click", () => {
            this.cameraFacing = this.cameraFacing === "environment" ? "user" : "environment";
            this.selectedDeviceId = "";
            const flipBtn = document.getElementById("btn-cam-flip");
            flipBtn.textContent = this.cameraFacing === "environment" ? "REAR" : "FRONT";
            if (this.mediaStream)
                void this.startCamera();
        });
        const camSelect = document.getElementById("camera-device-select");
        camSelect?.addEventListener("change", () => {
            this.selectedDeviceId = camSelect.value;
            if (this.mediaStream)
                void this.startCamera();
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
            this.demoTrail = [];
            this.rewardHistory = [];
            this.errorHistory = [];
            this.renderPathCanvas();
            this.renderCurves();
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
        fileInput?.addEventListener("change", () => void this.handleWeightImport(fileInput));
        document.getElementById("btn-export-weights")?.addEventListener("click", () => void this.handleWeightExport());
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
            this.demoTrail = [];
            this.renderPathCanvas();
        });
        document.getElementById("btn-push-template")?.addEventListener("click", () => {
            if (this.templateWaypoints.length === 0)
                return;
            this.sendWs({ type: "template", points: this.templateWaypoints });
            this.appendLog(`TEMPLATE PUSHED (${this.templateWaypoints.length} pts)`, true);
        });
        // Touch & mouse pointer drawing on 2D path canvas (Lenovo D33 friendly)
        this.pathCanvas.addEventListener("pointerdown", (e) => {
            if (!this.isDrawMode)
                return;
            this.isPointerDown = true;
            this.pathCanvas.setPointerCapture(e.pointerId);
            this.templateWaypoints = [this.canvasToNormalized(e)];
            this.renderPathCanvas();
        });
        this.pathCanvas.addEventListener("pointermove", (e) => {
            if (!this.isDrawMode || !this.isPointerDown)
                return;
            this.templateWaypoints.push(this.canvasToNormalized(e));
            this.renderPathCanvas();
        });
        window.addEventListener("pointerup", () => {
            this.isPointerDown = false;
        });
        // Manual Jog Buttons
        document.querySelectorAll(".jog-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                const motor = Number(btn.dataset.motor);
                const dir = Number(btn.dataset.dir);
                const stepSize = Number(document.getElementById("jog-steps").value);
                void this.sendJog(motor, dir * stepSize);
            });
        });
        document.getElementById("btn-home")?.addEventListener("click", () => {
            this.sendWs({ type: "home" });
        });
        document.getElementById("btn-clear-log")?.addEventListener("click", () => {
            document.getElementById("uart-log").innerHTML = "";
        });
    }
    async startCamera() {
        if (!navigator.mediaDevices?.getUserMedia) {
            this.appendLog("WEBRTC CAMERA UNAVAILABLE (HTTPS/LOCALHOST REQUIRED)", false);
            return;
        }
        this.stopCamera();
        try {
            const videoConstraint = this.selectedDeviceId
                ? { deviceId: { exact: this.selectedDeviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
                : { facingMode: { ideal: this.cameraFacing }, width: { ideal: 640 }, height: { ideal: 480 } };
            this.mediaStream = await navigator.mediaDevices.getUserMedia({
                video: videoConstraint,
                audio: false,
            });
            this.videoEl.srcObject = this.mediaStream;
            await this.videoEl.play();
            this.videoEl.classList.remove("hidden");
            this.camPlaceholder.classList.add("hidden");
            const camBtn = document.getElementById("btn-cam-toggle");
            camBtn.textContent = "STOP CAM";
            camBtn.classList.add("active");
            const camBadge = document.getElementById("badge-cam");
            camBadge.textContent = `CAM: ${this.cameraFacing.toUpperCase()}`;
            camBadge.className = "badge badge-online";
            await this.populateCameraDevices();
            this.startFramePump();
            this.appendLog("WEBRTC CAMERA ACTIVE", true);
        }
        catch {
            this.appendLog("CAMERA PERMISSION / DEVICE ERROR", false);
            this.stopCamera();
        }
    }
    stopCamera() {
        if (this.frameTimer !== null) {
            window.clearInterval(this.frameTimer);
            this.frameTimer = null;
        }
        if (this.mediaStream) {
            this.mediaStream.getTracks().forEach((t) => t.stop());
            this.mediaStream = null;
        }
        this.videoEl.srcObject = null;
        this.videoEl.classList.add("hidden");
        this.camPlaceholder.classList.remove("hidden");
        const camBtn = document.getElementById("btn-cam-toggle");
        camBtn.textContent = "START CAM";
        camBtn.classList.remove("active");
        const camBadge = document.getElementById("badge-cam");
        camBadge.textContent = "CAM: OFF";
        camBadge.className = "badge badge-offline";
    }
    async populateCameraDevices() {
        if (!navigator.mediaDevices?.enumerateDevices)
            return;
        const devices = await navigator.mediaDevices.enumerateDevices();
        const cams = devices.filter((d) => d.kind === "videoinput");
        const select = document.getElementById("camera-device-select");
        const prev = this.selectedDeviceId;
        select.innerHTML = `<option value="">Auto (${this.cameraFacing})</option>`;
        cams.forEach((cam, idx) => {
            const opt = document.createElement("option");
            opt.value = cam.deviceId;
            opt.textContent = cam.label || `Camera ${idx + 1}`;
            if (cam.deviceId === prev)
                opt.selected = true;
            select.appendChild(opt);
        });
    }
    startFramePump() {
        if (this.frameTimer !== null) {
            window.clearInterval(this.frameTimer);
        }
        this.frameTimer = window.setInterval(() => {
            if (!this.mediaStream || !this.ws || this.ws.readyState !== WebSocket.OPEN)
                return;
            if (this.videoEl.readyState < HTMLMediaElement.HAVE_CURRENT_DATA)
                return;
            this.captureCtx.drawImage(this.videoEl, 0, 0, this.captureCanvas.width, this.captureCanvas.height);
            const dataUrl = this.captureCanvas.toDataURL("image/jpeg", 0.65);
            this.sendWs({
                type: "camera_frame",
                image: dataUrl,
                facing: this.cameraFacing,
            });
        }, 66);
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
            void this.refreshStatus();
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
            this.appendLog("WS DISCONNECTED", false);
        };
    }
    disconnect() {
        this.ws?.close();
        this.ws = null;
    }
    async refreshStatus() {
        try {
            const res = await fetch(`${this.getBaseUrl()}/api/status`, {
                headers: { Authorization: `Bearer ${this.getToken()}` },
            });
            if (!res.ok)
                return;
            const data = await res.json();
            if (Array.isArray(data.architecture)) {
                document.getElementById("nn-arch").textContent = data.architecture.join("→");
            }
            if (data.bridge?.port) {
                document.getElementById("bridge-port-label").textContent =
                    `${data.bridge.port} (${data.bridge.connected ? "LINK" : "SIM"})`;
            }
        }
        catch {
            // ignore status poll error
        }
    }
    async reconnectBridge() {
        try {
            const res = await fetch(`${this.getBaseUrl()}/api/bridge/reconnect`, {
                method: "POST",
                headers: { Authorization: `Bearer ${this.getToken()}` },
            });
            const data = await res.json();
            this.appendLog(data.ok ? `C3 BRIDGE BOUND (${data.bridge?.port ?? ""})` : "C3 BRIDGE NOT FOUND", Boolean(data.ok));
            void this.refreshStatus();
        }
        catch {
            this.appendLog("BRIDGE RECONNECT FAILED", false);
        }
    }
    updateConnectionUi(connected) {
        const wsBadge = document.getElementById("badge-ws");
        wsBadge.textContent = connected ? "WS: ONLINE" : "WS: OFFLINE";
        wsBadge.className = `badge ${connected ? "badge-online" : "badge-offline"}`;
        document.getElementById("btn-connect").disabled = connected;
        document.getElementById("btn-disconnect").disabled = !connected;
        document.getElementById("btn-bridge-reconnect").disabled = !connected;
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
        if (frame.uart) {
            const uartBadge = document.getElementById("badge-uart");
            if (!frame.uart.connected) {
                uartBadge.textContent = "ESP-NOW: NO C3";
                uartBadge.className = "badge badge-offline";
            }
            else {
                uartBadge.textContent = frame.uart.ack ? "ESP-NOW: 0x06 ACK" : "ESP-NOW: NO ACK";
                uartBadge.className = `badge ${frame.uart.ack ? "badge-online" : "badge-warn"}`;
            }
            document.getElementById("uart-last-hex").textContent = `PKT: ${frame.uart.hex}`;
            if (frame.uart.sent) {
                const seqTxt = frame.uart.seq !== undefined ? `#${frame.uart.seq} ` : "";
                this.appendLog(`${seqTxt}${frame.uart.hex}`, frame.uart.ack);
            }
        }
        if (frame.joints) {
            const m3 = frame.joints.m3 !== undefined ? frame.joints.m3 : "--";
            document.getElementById("joint-pos").textContent = `${frame.joints.m1} / ${frame.joints.m2} / ${m3}`;
        }
        if (frame.type !== "telemetry")
            return;
        if (frame.epoch !== undefined) {
            document.getElementById("kpi-epoch").textContent = String(frame.epoch);
        }
        if (frame.step !== undefined) {
            document.getElementById("kpi-step").textContent = String(frame.step);
        }
        if (frame.tracking_error !== undefined) {
            const errTxt = frame.tracking_error !== null ? frame.tracking_error.toFixed(4) : "--";
            document.getElementById("kpi-error").textContent = errTxt;
            document.getElementById("curve-err-val").textContent = errTxt;
            if (frame.tracking_error !== null && frame.running) {
                this.errorHistory.push(frame.tracking_error);
                if (this.errorHistory.length > 140)
                    this.errorHistory.shift();
            }
        }
        if (frame.reward !== undefined) {
            const rewTxt = frame.reward.toFixed(2);
            document.getElementById("kpi-reward").textContent = rewTxt;
            document.getElementById("curve-rew-val").textContent = rewTxt;
            if (frame.running) {
                this.rewardHistory.push(frame.reward);
                if (this.rewardHistory.length > 140)
                    this.rewardHistory.shift();
            }
        }
        if (frame.reward_delta !== undefined && frame.reward_delta > 0) {
            const panel = document.getElementById("path-panel");
            panel.classList.add("reward-flash");
            window.setTimeout(() => panel.classList.remove("reward-flash"), 140);
        }
        if (frame.epsilon !== undefined) {
            document.getElementById("kpi-epsilon").textContent = frame.epsilon.toFixed(2);
        }
        if (frame.running !== undefined) {
            document.getElementById("agent-state").textContent = frame.running ? "RL ACTIVE" : "PAUSED";
        }
        if (frame.led) {
            this.currentLed = frame.led;
            document.getElementById("coord-led").textContent = frame.led.detected
                ? `ARM LED: (${frame.led.x.toFixed(3)}, ${frame.led.y.toFixed(3)})`
                : "ARM LED: LOST";
            if (frame.led.detected) {
                this.ledTrail.push({ x: frame.led.x, y: frame.led.y });
                if (this.ledTrail.length > 350)
                    this.ledTrail.shift();
            }
        }
        if (frame.demo) {
            this.currentDemo = frame.demo;
            document.getElementById("coord-demo").textContent = frame.demo.detected
                ? `DEMO: (${frame.demo.x.toFixed(3)}, ${frame.demo.y.toFixed(3)})`
                : "DEMO: IDLE";
            if (frame.demo.detected) {
                this.demoTrail.push({ x: frame.demo.x, y: frame.demo.y });
                if (this.demoTrail.length > 350)
                    this.demoTrail.shift();
            }
        }
        if (frame.target) {
            this.currentTarget = frame.target;
            document.getElementById("coord-target").textContent =
                `GOAL: (${frame.target.x.toFixed(3)}, ${frame.target.y.toFixed(3)})`;
        }
        this.renderCameraOverlay();
        this.renderPathCanvas();
        this.renderCurves();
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
    isFiniteTensorArray(node) {
        if (typeof node === "number")
            return Number.isFinite(node);
        if (!Array.isArray(node) || node.length === 0)
            return false;
        return node.every((item) => this.isFiniteTensorArray(item));
    }
    validateWeights(data) {
        if (typeof data !== "object" || data === null || Array.isArray(data))
            return false;
        const obj = data;
        if (!Array.isArray(obj.weights) || !Array.isArray(obj.biases))
            return false;
        if (obj.weights.length === 0 || obj.weights.length !== obj.biases.length)
            return false;
        return (obj.weights.every((w) => this.isFiniteTensorArray(w)) &&
            obj.biases.every((b) => this.isFiniteTensorArray(b)));
    }
    async handleWeightImport(input) {
        const file = input.files?.[0];
        if (!file)
            return;
        try {
            const text = await file.text();
            const parsed = JSON.parse(text);
            if (!this.validateWeights(parsed)) {
                this.appendLog("WEIGHT VALIDATION FAILED (Expected weights/biases JSON)", false);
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
            this.appendLog(res.ok ? "NN WEIGHTS IMPORTED" : `IMPORT FAILED (${res.status})`, res.ok);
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
        this.renderPathCanvas();
    }
    canvasToNormalized(e) {
        const rect = this.pathCanvas.getBoundingClientRect();
        return {
            x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
            y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
        };
    }
    renderCameraOverlay() {
        const { width, height } = this.camOverlay;
        const ctx = this.camOverlayCtx;
        ctx.clearRect(0, 0, width, height);
        if (this.currentDemo?.detected) {
            const dx = this.currentDemo.x * width;
            const dy = this.currentDemo.y * height;
            ctx.strokeStyle = "#22d3ee";
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(dx, dy, 14, 0, Math.PI * 2);
            ctx.stroke();
        }
        if (this.currentLed?.detected) {
            const lx = this.currentLed.x * width;
            const ly = this.currentLed.y * height;
            ctx.strokeStyle = "#d4af37";
            ctx.lineWidth = 2;
            ctx.strokeRect(lx - 12, ly - 12, 24, 24);
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(lx, ly, 3, 0, Math.PI * 2);
            ctx.fill();
        }
    }
    renderPathCanvas() {
        const { width, height } = this.pathCanvas;
        const ctx = this.pathCtx;
        ctx.clearRect(0, 0, width, height);
        // Subtle Cartesian grid
        ctx.strokeStyle = "rgba(139, 152, 177, 0.14)";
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
        // Fallback Target Template (Dashed Gold)
        if (this.templateWaypoints.length > 1) {
            ctx.strokeStyle = "rgba(212, 175, 55, 0.45)";
            ctx.lineWidth = 3;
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
        // Live Demonstration Trajectory (Cyan)
        if (this.demoTrail.length > 1) {
            ctx.strokeStyle = "#22d3ee";
            ctx.lineWidth = 2.25;
            ctx.beginPath();
            this.demoTrail.forEach((pt, idx) => {
                const px = pt.x * width;
                const py = pt.y * height;
                if (idx === 0)
                    ctx.moveTo(px, py);
                else
                    ctx.lineTo(px, py);
            });
            ctx.stroke();
        }
        // Arm End-Effector Trajectory (Gold)
        if (this.ledTrail.length > 1) {
            ctx.strokeStyle = "#d4af37";
            ctx.lineWidth = 2.5;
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
        // Active Goal Crosshair (Cyan)
        if (this.currentTarget) {
            const tx = this.currentTarget.x * width;
            const ty = this.currentTarget.y * height;
            ctx.strokeStyle = "#22d3ee";
            ctx.lineWidth = 1.75;
            ctx.beginPath();
            ctx.arc(tx, ty, 9, 0, Math.PI * 2);
            ctx.moveTo(tx - 13, ty);
            ctx.lineTo(tx + 13, ty);
            ctx.moveTo(tx, ty - 13);
            ctx.lineTo(tx, ty + 13);
            ctx.stroke();
        }
        // Current Arm End-Effector Reticle (Gold + White center)
        if (this.currentLed?.detected) {
            const lx = this.currentLed.x * width;
            const ly = this.currentLed.y * height;
            ctx.strokeStyle = "#f0cf65";
            ctx.lineWidth = 2;
            ctx.strokeRect(lx - 11, ly - 11, 22, 22);
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            ctx.arc(lx, ly, 3, 0, Math.PI * 2);
            ctx.fill();
        }
    }
    drawSeries(values, color, width, height) {
        if (values.length < 2)
            return;
        const ctx = this.curvesCtx;
        const min = Math.min(...values);
        const max = Math.max(...values);
        const span = max - min || 1;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        values.forEach((val, idx) => {
            const x = (idx / (values.length - 1)) * (width - 20) + 10;
            const y = height - 14 - ((val - min) / span) * (height - 28);
            if (idx === 0)
                ctx.moveTo(x, y);
            else
                ctx.lineTo(x, y);
        });
        ctx.stroke();
    }
    renderCurves() {
        const { width, height } = this.curvesCanvas;
        const ctx = this.curvesCtx;
        ctx.clearRect(0, 0, width, height);
        // Horizontal baseline guides
        ctx.strokeStyle = "rgba(139, 152, 177, 0.12)";
        ctx.lineWidth = 1;
        for (let i = 1; i < 4; i++) {
            const y = (height / 4) * i;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(width, y);
            ctx.stroke();
        }
        this.drawSeries(this.errorHistory, "#22d3ee", width, height);
        this.drawSeries(this.rewardHistory, "#d4af37", width, height);
    }
    appendLog(message, ok) {
        const log = document.getElementById("uart-log");
        const row = document.createElement("div");
        row.className = "log-entry";
        const ts = new Date().toISOString().split("T")[1].slice(0, 8);
        const tsSpan = document.createElement("span");
        tsSpan.className = "muted";
        tsSpan.textContent = ts;
        const msgSpan = document.createElement("span");
        msgSpan.className = ok ? "log-ack" : "log-err";
        msgSpan.textContent = message;
        row.append(tsSpan, msgSpan);
        log.prepend(row);
        if (log.children.length > 60) {
            log.lastElementChild?.remove();
        }
    }
}
window.addEventListener("DOMContentLoaded", () => {
    new AletheiaDashboard();
});
