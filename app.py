from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
import pandas as pd
import io
import pickle
from typing import Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error

app = FastAPI(title="ML Model Training API")

# Lưu dữ liệu và models
processed_data_store = None
trained_models = {}

# ===== Tiền xử lý =====
@app.post("/preprocess")
async def preprocess_data(
    file: UploadFile = File(...),
    scaler: str = Form(...),
    use_pca: bool = Form(...),
    pca_components: Optional[int] = Form(None)
):
    global processed_data_store

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        # Giả sử cột cuối là target
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        # Scaler
        if scaler == "StandardScaler":
            X = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
        elif scaler == "MinMaxScaler":
            X = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns)
        elif scaler == "RobustScaler":
            X = pd.DataFrame(RobustScaler().fit_transform(X), columns=X.columns)

        # PCA
        if use_pca:
            n = pca_components or min(X.shape[1], 2)
            pca = PCA(n_components=n)
            X = pd.DataFrame(pca.fit_transform(X), columns=[f"PC{i+1}" for i in range(n)])

        processed_data_store = (X, y)
        df_preview = pd.concat([X, y], axis=1).head(5)

        return {"message": "Đã tiền xử lý dữ liệu thành công.", "data": df_preview.to_dict(orient="records")}

    except Exception as e:
        return {"error": f"Lỗi khi tiền xử lý: {e}"}


# ===== Huấn luyện =====
@app.post("/train")
async def train_all_models():
    global processed_data_store, trained_models
    if processed_data_store is None:
        return {"error": "Chưa có dữ liệu được tiền xử lý."}

    X, y = processed_data_store
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Lasso": Lasso(),
        "ElasticNet": ElasticNet(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest": RandomForestRegressor(),
        "SVR": SVR()
    }

    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)

        trained_models[name] = model
        metrics[name] = {"R2": round(r2, 3), "MSE": round(mse, 3)}

        # Lưu model ra file (tùy chọn)
        with open(f"model_{name.replace(' ', '_')}.pkl", "wb") as f:
            pickle.dump(model, f)

    return {"message": "Huấn luyện thành công tất cả mô hình.", "metrics": metrics}


# ===== Dự đoán từ file =====
@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = Form(...)):
    global trained_models

    if model_name not in trained_models:
        return {"error": f"Model '{model_name}' chưa được huấn luyện."}

    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    model = trained_models[model_name]
    preds = model.predict(df)
    df["Predicted"] = preds
    return {"message": f"Dự đoán thành công với {model_name}.", "data": df.head(10).to_dict(orient="records")}


# ===== Dự đoán từ input tay =====
class PredictInput(BaseModel):
    model_name: str
    features: dict

@app.post("/predict_row")
async def predict_row(data: PredictInput):
    global trained_models
    if data.model_name not in trained_models:
        return {"error": f"Model '{data.model_name}' chưa được huấn luyện."}

    X = pd.DataFrame([data.features])
    model = trained_models[data.model_name]
    y_pred = model.predict(X)[0]
    return {"message": "Dự đoán thành công.", "prediction": float(y_pred)}
