from fastapi import FastAPI, Query
from typing import Optional

app = FastAPI(title="Agentic AI – Demand Blocking & Rebooking")


@app.get("/")
def health_check():
    return {"status": "Agentic AI system running"}


# --- Pipeline: Sense → Predict → Decide → Reserve ---


@app.get("/pipeline/run")
def run_pipeline(
    horizon_days: int = Query(14, ge=7, le=30),
    rate_type: str = Query("fixed_negotiated", description="fixed_negotiated | preferred_allocation"),
    simulate_reserve: bool = Query(True, description="Simulate block (no external supplier API)"),
):
    """Run full pipeline: Sense (Excel) → Predict (ML sell-out) → Decide → Reserve."""
    from pipeline.run_pipeline import run_full_pipeline, PipelineResult

    result: PipelineResult = run_full_pipeline(
        horizon_days=horizon_days,
        rate_type=rate_type,
        simulate_reserve=simulate_reserve,
    )
    return {
        "summary": result.summary(),
        "predictions": result.predict.to_dataframe().to_dict(orient="records"),
        "decisions": result.decide.to_dataframe().to_dict(orient="records"),
        "blocks_confirmed": [c.to_dict() for c in result.reserve],
    }


@app.get("/pipeline/sense")
def step_sense():
    """Step 1: Sense – data ingestion from Excel (EXCEL_PATH) only."""
    from pipeline.sense import run_sense

    out = run_sense()
    return out.to_dict()


@app.get("/pipeline/predict")
def step_predict(horizon_days: int = Query(14, ge=7, le=30)):
    """Step 2: Predict – ML sell-out probability, demand index, booking surge, price inflation."""
    from pipeline.sense import run_sense
    from pipeline.predict import run_predict

    sense = run_sense()
    predict = run_predict(sense, horizon_days=horizon_days)
    return {
        "horizon_days": predict.horizon_days,
        "predictions": predict.to_dataframe().to_dict(orient="records"),
    }


@app.get("/pipeline/decide")
def step_decide(horizon_days: int = Query(14, ge=7, le=30)):
    """Step 3: Decide – blocking strategy (property, date range, rooms, supplier, revenue uplift)."""
    from pipeline.sense import run_sense
    from pipeline.predict import run_predict
    from pipeline.decide import run_decide

    sense = run_sense()
    predict = run_predict(sense, horizon_days=horizon_days)
    decide = run_decide(sense, predict, horizon_days=horizon_days)
    return {"decisions": decide.to_dataframe().to_dict(orient="records")}


@app.post("/pipeline/reserve")
def step_reserve(rate_type: str = Query("fixed_negotiated"), simulate: bool = Query(True)):
    """Step 4: Reserve – execute block (simulate or call supplier)."""
    from pipeline.sense import run_sense
    from pipeline.predict import run_predict
    from pipeline.decide import run_decide
    from pipeline.reserve import run_reserve

    sense = run_sense()
    predict = run_predict(sense)
    decide = run_decide(sense, predict)
    confirmations = run_reserve(decide, rate_type=rate_type, simulate=simulate)
    return {"blocks": [c.to_dict() for c in confirmations]}


@app.post("/pipeline/train")
def train_sellout_model():
    """Train the ML sell-out model from Excel (EXCEL_PATH). Run once before Predict/Decide/Reserve."""
    from pipeline.ml_sellout import train

    train(excel_path=None, save=True)
    return {"status": "Model trained and saved", "model": "GradientBoostingClassifier"}


@app.get("/blocks")
def list_blocks():
    """List all stored block confirmations (from Reserve step)."""
    from pipeline.reserve import get_block_store

    return {"blocks": get_block_store()}
