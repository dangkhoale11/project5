
import requests

API_URL = "http://127.0.0.1:8000"

# Train the model using the API
with open("dummy_data.csv", "rb") as f:
    files = {"file": f}
    data = {
        "test_size": 0.25,
        "random_state": 42,
        "outlier_method": "both",
        "skew_threshold": 1.0,
        "use_polynomial": "False",
        "poly_degree": 2,
        "top_n_features": 10,
        "n_trials": 20,
        "selected_models": "Ridge,RandomForest",
    }
    response = requests.post(f"{API_URL}/upload-and-train", files=files, data=data)
    if response.status_code == 200:
        print("Model trained successfully")
    else:
        print(f"Error training model: {response.text}")
