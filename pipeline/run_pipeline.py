"""
Orchestrate full pipeline: Sense → Predict → Decide → Reserve
"""
from dataclasses import dataclass, field
from typing import Optional

from pipeline.sense import SenseOutput, run_sense
from pipeline.predict import PredictOutput, run_predict
from pipeline.decide import DecideOutput, run_decide
from pipeline.reserve import BlockConfirmation, run_reserve
from pipeline.config import FORECAST_DAYS


@dataclass
class PipelineResult:
    """Result of running the full pipeline."""

    sense: SenseOutput = field(default_factory=SenseOutput)
    predict: PredictOutput = field(default_factory=PredictOutput)
    decide: DecideOutput = field(default_factory=DecideOutput)
    reserve: list[BlockConfirmation] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "sense": self.sense.to_dict(),
            "predictions_count": len(self.predict.predictions),
            "decisions_count": len(self.decide.decisions),
            "blocks_confirmed": len(self.reserve),
        }


def run_full_pipeline(
    excel_path: Optional[str] = None,
    horizon_days: int = FORECAST_DAYS,
    rate_type: str = "fixed_negotiated",
    simulate_reserve: bool = True,
) -> PipelineResult:
    """
    Run: Sense → Predict (ML sell-out) → Decide → Reserve. Data from Excel only (EXCEL_PATH).
    """
    sense = run_sense(excel_path=excel_path)
    predict = run_predict(sense, horizon_days=horizon_days)
    decide = run_decide(sense, predict, horizon_days=horizon_days)
    reserve = run_reserve(decide, rate_type=rate_type, simulate=simulate_reserve)

    return PipelineResult(sense=sense, predict=predict, decide=decide, reserve=reserve)
