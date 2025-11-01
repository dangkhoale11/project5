import sys
import os
import io
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import List, Optional

# Add the shared directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'shared')))

from model_trainer import HousePriceModelTrainer

app = FastAPI(title="House Price Prediction API")

# In-memory storage for the trainer
trainer_instance = None

class TrainRequest(BaseModel):
    test_size: float = 0.25
    random_state: int = 42
    outlier_method: str = 'both'
    skew_threshold: float = 1.0
    use_polynomial: bool = False
    poly_degree: int = 2
    top_n_features: int = 10
    n_trials: int = 20
    selected_models: List[str]

@app.post("/upload-and-train")
async def upload_and_train(
    file: UploadFile = File(...),
    test_size: float = Form(0.25),
    random_state: int = Form(42),
    outlier_method: str = Form('both'),
    skew_threshold: float = Form(1.0),
    use_polynomial: bool = Form(False),
    poly_degree: int = Form(2),
    top_n_features: int = Form(10),
    n_trials: int = Form(20),
    selected_models: str = Form(...)
):
    global trainer_instance
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        models = selected_models.split(',')

        trainer_instance = HousePriceModelTrainer(random_state=random_state)

        trainer_instance.load_data(df)

        if outlier_method != 'none':
            trainer_instance.handle_outliers(method=outlier_method, skew_threshold=skew_threshold)

        trainer_instance.split_data(test_size=test_size)

        if use_polynomial:
            trainer_instance.prepare_features(
                use_polynomial=True,
                poly_degree=poly_degree,
                top_n_features=top_n_features
            )
        else:
            trainer_instance.prepare_features(use_polynomial=False)

        trainer_instance.train_models(
            model_names=models,
            n_trials=n_trials,
            show_progress=False
        )

        results = trainer_instance.get_results_summary()
        return {
            "message": "Training completed successfully!",
            "results": results.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/results")
async def get_results():
    if trainer_instance is None:
        raise HTTPException(status_code=404, detail="No model has been trained yet.")

    results = trainer_instance.get_results_summary()
    return results.to_dict(orient="records")

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = Form(...)):
    if trainer_instance is None:
        raise HTTPException(status_code=404, detail="No model has been trained yet.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        predictions = trainer_instance.predict(df, model_name)

        result_df = df.copy()
        result_df['Predicted_Price'] = predictions

        return result_df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def get_status():
    if trainer_instance:
        return {"status": "trained", "models": list(trainer_instance.models.keys())}
    return {"status": "not_trained"}
