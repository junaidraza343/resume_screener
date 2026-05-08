let selectedFile = null;
let selectedAlgo = "KNN";

// ========== Algorithm Selection ==========
function selectAlgo(algo) {
    selectedAlgo = algo;
    document.querySelectorAll('.algo-btn').forEach(b => b.classList.remove('active'));
    event.target.classList.add('active');
    document.getElementById('csvAlgoLabel').textContent = algo;
    document.getElementById('imgAlgoLabel').textContent = algo;
}

// ========== Tab Switching ==========
function switchTab(tab) {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));

    if (tab === 'csv') {
        document.querySelectorAll('.tab')[0].classList.add('active');
        document.getElementById('csvTab').classList.add('active');
    } else {
        document.querySelectorAll('.tab')[1].classList.add('active');
        document.getElementById('imageTab').classList.add('active');
    }
}

// ========== File Upload ==========
function handleFile(input) {
    if (input.files.length > 0) {
        selectedFile = input.files[0];
        document.getElementById("uploadText").textContent = selectedFile.name;
        document.getElementById("uploadZone").classList.add("has-file");
    }
}

// ========== CSV Resume Analysis ==========
async function analyzeResume() {
    const text = document.getElementById("resumeInput").value.trim();
    const btnText = document.getElementById("btnText");
    const btnLoader = document.getElementById("btnLoader");
    const resultCard = document.getElementById("resultCard");

    if (!text && !selectedFile) {
        alert("Please upload a resume or paste text first!");
        return;
    }

    btnText.textContent = "Analyzing...";
    btnLoader.classList.remove("hidden");
    resultCard.classList.add("hidden");

    try {
        const formData = new FormData();
        formData.append("algorithm", selectedAlgo);
        if (selectedFile) {
            formData.append("resume", selectedFile);
        } else {
            formData.append("text", text);
        }

        const response = await fetch("/predict", {
            method: "POST",
            body: formData,
        });

        const data = await response.json();

        if (data.error) {
            alert(data.error);
            return;
        }

        document.getElementById("categoryText").textContent = data.category;
        document.getElementById("algoUsedText").textContent =
            `Classified using ${data.algorithm}`;

        // Show all algorithms comparison
        const compareDiv = document.getElementById("algoCompare");
        compareDiv.innerHTML = "";
        for (const [algo, cat] of Object.entries(data.all_predictions)) {
            const item = document.createElement("div");
            item.className = "compare-item" + (algo === data.algorithm ? " active-algo" : "");
            item.innerHTML = `
                <span class="compare-algo">${algo}</span>
                <span class="compare-result">${cat}</span>
            `;
            compareDiv.appendChild(item);
        }

        document.getElementById("wordCount").textContent = data.word_count;
        resultCard.classList.remove("hidden");
    } catch (error) {
        alert("Error analyzing resume. Please try again.");
        console.error(error);
    } finally {
        btnText.textContent = "Classify Resume";
        btnLoader.classList.add("hidden");
    }
}

// ========== Image (Digit) Canvas ==========
const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
let isDrawing = false;

ctx.fillStyle = "black";
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = "white";
ctx.lineWidth = 18;
ctx.lineCap = "round";
ctx.lineJoin = "round";

canvas.addEventListener("mousedown", (e) => {
    isDrawing = true;
    ctx.beginPath();
    ctx.moveTo(e.offsetX, e.offsetY);
});

canvas.addEventListener("mousemove", (e) => {
    if (!isDrawing) return;
    ctx.lineTo(e.offsetX, e.offsetY);
    ctx.stroke();
});

canvas.addEventListener("mouseup", () => { isDrawing = false; });
canvas.addEventListener("mouseleave", () => { isDrawing = false; });

// Touch support
canvas.addEventListener("touchstart", (e) => {
    e.preventDefault();
    isDrawing = true;
    const touch = e.touches[0];
    const rect = canvas.getBoundingClientRect();
    ctx.beginPath();
    ctx.moveTo(touch.clientX - rect.left, touch.clientY - rect.top);
});

canvas.addEventListener("touchmove", (e) => {
    e.preventDefault();
    if (!isDrawing) return;
    const touch = e.touches[0];
    const rect = canvas.getBoundingClientRect();
    ctx.lineTo(touch.clientX - rect.left, touch.clientY - rect.top);
    ctx.stroke();
});

canvas.addEventListener("touchend", () => { isDrawing = false; });

function clearCanvas() {
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    document.getElementById("digitResultCard").classList.add("hidden");
}

function getCanvasPixels() {
    const pixels = [];
    const cellW = canvas.width / 8;
    const cellH = canvas.height / 8;
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            let sum = 0;
            let count = 0;
            const startX = Math.floor(col * cellW);
            const startY = Math.floor(row * cellH);
            const endX = Math.floor((col + 1) * cellW);
            const endY = Math.floor((row + 1) * cellH);

            for (let y = startY; y < endY; y++) {
                for (let x = startX; x < endX; x++) {
                    const idx = (y * canvas.width + x) * 4;
                    sum += imageData.data[idx];
                    count++;
                }
            }
            pixels.push((sum / count / 255) * 16);
        }
    }
    return pixels;
}

async function predictDigit() {
    const pixels = getCanvasPixels();
    const btnText = document.getElementById("imgBtnText");
    const btnLoader = document.getElementById("imgBtnLoader");
    const resultCard = document.getElementById("digitResultCard");

    const totalBrightness = pixels.reduce((a, b) => a + b, 0);
    if (totalBrightness < 5) {
        alert("Please draw a digit first!");
        return;
    }

    btnText.textContent = "Predicting...";
    btnLoader.classList.remove("hidden");
    resultCard.classList.add("hidden");

    try {
        const response = await fetch("/predict-image", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pixels: pixels, algorithm: selectedAlgo }),
        });

        const data = await response.json();

        if (data.error) {
            alert(data.error);
            return;
        }

        document.getElementById("digitIcon").textContent = data.prediction;
        document.getElementById("digitText").textContent = "Predicted: Digit " + data.prediction;
        document.getElementById("digitAlgoText").textContent = `Using ${data.algorithm}`;

        // Show all algorithms comparison
        const compareDiv = document.getElementById("digitAlgoCompare");
        compareDiv.innerHTML = "";
        for (const [algo, digit] of Object.entries(data.all_predictions)) {
            const item = document.createElement("div");
            item.className = "compare-item" + (algo === data.algorithm ? " active-algo" : "");
            item.innerHTML = `
                <span class="compare-algo">${algo}</span>
                <span class="compare-result">Digit ${digit}</span>
            `;
            compareDiv.appendChild(item);
        }

        resultCard.classList.remove("hidden");
    } catch (error) {
        alert("Error predicting digit. Please try again.");
        console.error(error);
    } finally {
        btnText.textContent = "Predict Digit";
        btnLoader.classList.add("hidden");
    }
}

document.getElementById("resumeInput").addEventListener("keydown", function (e) {
    if (e.ctrlKey && e.key === "Enter") analyzeResume();
});
