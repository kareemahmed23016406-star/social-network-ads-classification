import argparse
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def main(data_path: str):
    data = pd.read_csv(data_path)

    # Your original selection
    x = data.iloc[:, 1:4].copy()
    y = data.iloc[:, -1].copy()

    # Gender mapping (same as notebook)
    if "Gender" in x.columns:
        x["Gender"] = x["Gender"].map({"Male": 1, "Female": 0})

    # MinMax scaling
    sc = MinMaxScaler()
    x = sc.fit_transform(x)

    # Train/test split
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.1, random_state=42
    )

    # SVM
    model = SVC()
    model.fit(x_train, y_train)
    print("SVC test score:", model.score(x_test, y_test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/Social_Network_Ads.csv")
    args = parser.parse_args()
    main(args.data_path)
