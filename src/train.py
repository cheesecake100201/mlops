import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib
import yaml
import mlflow
import mlflow.sklearn

CONFIG_PATH = "config.yaml"
def main():
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    model_cfg = config["model"]
    output_cfg = config["output"]

    mlflow.set_experiment("mlflow-crash")

    with mlflow.start_run():
        mlflow.log_param("test_size", data_cfg["test_size"])
        mlflow.log_param("random_state", data_cfg["random_state"])
        mlflow.log_param("model_type", model_cfg["type"])


    df = pd.read_csv(data_cfg["path"])

    X = df[["feature"]]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=data_cfg["test_size"], random_state=data_cfg["random_state"]
    )

    print("Training model...")
    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)

    mlflow.log_metric("mse", mse)

    print("Saving model...")
    joblib.dump(model, output_cfg["model_path"])
    mlflow.log_artifact(output_cfg["model_path"])

    print("Training complete.")
    print(f"MSE: {mse}")


if __name__ == "__main__":
    main()