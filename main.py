
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from Bakend.gemini import ask_gemini

# Project directory
BASE_DIR = Path(__file__).resolve().parent

FEATURE_COLUMNS = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]

# Load saved ML files
model = joblib.load(BASE_DIR / "models" / "customers_behavior.pkl")
transformer = joblib.load(BASE_DIR / "models" / "customer_transformer.pkl")

# Create FastAPI app
app = FastAPI(title="Smart Customer Intelligence System")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_channel(channel: int) -> str:
    return "Hotel / Restaurant / Cafe" if channel == 1 else "Retail Customer"


# Customer input
class CustomerData(BaseModel):
    Fresh: float = Field(..., ge=0)
    Milk: float = Field(..., ge=0)
    Grocery: float = Field(..., ge=0)
    Frozen: float = Field(..., ge=0)
    Detergents_Paper: float = Field(..., ge=0)
    Delicassen: float = Field(..., ge=0)


# Gemini request input
class InsightRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    customer: CustomerData


# Home API
@app.get("/")
def home():
    return {"message": "Smart Customer Intelligence System Running"}


# Prediction API
@app.post("/predict")
def predict_customer(data: CustomerData):
    features = pd.DataFrame(
        [[getattr(data, col) for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )
    transformed_data = transformer.transform(features)
    prediction = model.predict(transformed_data)
    channel = int(prediction[0])

    return {
        "predicted_channel": channel,
        "customer_category": _format_channel(channel),
    }


# Gemini Insights API
@app.post("/insights")
def customer_insights(data: InsightRequest):
    question = data.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    prompt = f"""
    You are a customer data analyst.

    Customer spending:
    Fresh: {data.customer.Fresh}
    Milk: {data.customer.Milk}
    Grocery: {data.customer.Grocery}
    Frozen: {data.customer.Frozen}
    Detergents_Paper: {data.customer.Detergents_Paper}
    Delicassen: {data.customer.Delicassen}

    Question: {question}

    Explain spending patterns and give useful business insights.
    Use simple English.
    Do not make unsupported assumptions.
    """

    try:
        answer = ask_gemini(prompt)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Failed to generate AI insights. Please try again later.",
        ) from exc

    return {
        "question": question,
        "gemini_insights": answer,
    }


@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    try:
        df = pd.read_csv(file.file)
    except pd.errors.EmptyDataError as exc:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to parse CSV file.") from exc
    finally:
        await file.close()

    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file has no rows.")

    features = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if features.isna().any().any():
        raise HTTPException(
            status_code=400,
            detail="CSV feature columns must contain valid numeric values without missing entries.",
        )

    transformed = transformer.transform(features)
    predictions = model.predict(transformed)

    df["Predicted_Channel"] = predictions.astype(int)
    df["Customer_Category"] = [_format_channel(int(p)) for p in predictions]

    return {
        "total_customers": len(df),
        "predictions": df.to_dict(orient="records"),
    }