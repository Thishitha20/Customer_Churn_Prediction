
const form = document.getElementById("predictionForm");
const resultCard = document.getElementById("resultCard");
const errorMessage = document.getElementById("errorMessage");
const predictButton = document.getElementById("predictButton");

form.addEventListener("submit", async function (event) {
    event.preventDefault();

    errorMessage.textContent = "";
    resultCard.classList.add("hidden");
    predictButton.disabled = true;
    predictButton.textContent = "Predicting...";

    const formData = new FormData(form);
    const data = Object.fromEntries(formData.entries());

    // Convert numeric fields into numbers.
    data.SeniorCitizen = Number(data.SeniorCitizen);
    data.tenure = Number(data.tenure);
    data.MonthlyCharges = Number(data.MonthlyCharges);
    data.TotalCharges = Number(data.TotalCharges);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed.");
        }

        document.getElementById("prediction").textContent =
            result.prediction;

        document.getElementById("probability").textContent =
            result.churn_probability + "%";

        document.getElementById("risk").textContent =
            result.risk_level;
            // Generate customer-specific retention recommendations
const recommendationBox = document.getElementById("recommendationBox");
const recommendationList = document.getElementById("recommendationList");

recommendationList.innerHTML = "";

let recommendations = [];

if (result.risk_level === "High") {
    recommendations = [
        "Prioritize contacting this customer.",
        "Review the customer's contract and pricing.",
        "Offer a suitable retention discount or plan.",
        "Provide personalized customer support."
    ];
} else if (result.risk_level === "Medium") {
    recommendations = [
        "Monitor customer activity regularly.",
        "Offer suitable plan upgrades or benefits.",
        "Check whether the customer needs additional support."
    ];
} else {
    recommendations = [
        "Maintain good customer service.",
        "Continue providing relevant offers.",
        "Monitor customer satisfaction."
    ];
}

recommendations.forEach(item => {
    const li = document.createElement("li");
    li.textContent = item;
    recommendationList.appendChild(li);
});

recommendationBox.classList.remove("hidden");

        document.getElementById("resultMessage").textContent =
            result.prediction === "Churn"
                ? "This customer may leave. Consider retention strategies."
                : "The model predicts this customer is likely to stay.";

        resultCard.classList.remove("hidden");

    } catch (error) {
        errorMessage.textContent = error.message;
    } finally {
        predictButton.disabled = false;
        predictButton.textContent = "Predict Customer Churn";
    }
});
// Download customer prediction report
const downloadBtn = document.getElementById("downloadBtn");

downloadBtn.addEventListener("click", async function () {

    const form = document.getElementById("predictionForm");

    if (!form.checkValidity()) {
        form.reportValidity();
        return;
    }

    const formData = new FormData(form);
    const data = Object.fromEntries(formData.entries());

    const numericFields = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ];

    numericFields.forEach(field => {
        data[field] = Number(data[field]);
    });

    try {

        downloadBtn.disabled = true;
        downloadBtn.textContent = "Generating Report...";

        const response = await fetch("/download-report", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.error || "Report download failed.");
        }

        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);

        const link = document.createElement("a");
        link.href = url;
        link.download = "customer_churn_report.csv";

        document.body.appendChild(link);
        link.click();
        link.remove();

        window.URL.revokeObjectURL(url);

    } catch (error) {

        alert(error.message);

    } finally {

        downloadBtn.disabled = false;
        downloadBtn.textContent = "Download Prediction Report";

    }

});