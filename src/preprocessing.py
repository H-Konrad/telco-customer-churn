import pandas as pd

def clean_data(data):
    data = data.copy()

    data["SeniorCitizen"] = data["SeniorCitizen"].map({
        0: "No",
        1: "Yes"
    })

    data["Churn"] = data["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    data = data.drop(
        columns = ["customerID"]
    )

    return data

def add_new_customer(data):
    data = data.copy()

    data["new_customer"] = data["tenure"] <= 8

    return data

def add_tenure_buckets(data):
    data = data.copy()

    data["tenure_buckets"] = pd.cut(
        x = data["tenure"],
        bins = [-1, 6, 12, 24, 40, 56, 72],
        labels = ["0-6", "6-12", "12-24", "24-40", "40-56", "56-72"]
    )

    return data

def add_spending_ratio(data):
    data = data.copy()

    data["spending_ratio"] = data["MonthlyCharges"] / (data["TotalCharges"] / data["tenure"])
    data.loc[data["tenure"] == 0, "spending_ratio"] = 1.0

    return data

def add_service_count(data):
    data = data.copy()

    yes_services = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    no_services = "InternetService"

    data["service_count"] = (data[yes_services] == "Yes").sum(axis = 1) + (data[no_services] != "No")

    return data

def add_has_addon(data):
    with_multiplelines = [
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    data["has_addon"] = (data[with_multiplelines] == "Yes").any(axis = 1)

    return data

def create_features(data):
    data = add_new_customer(data)
    data = add_tenure_buckets(data)
    data = add_spending_ratio(data)
    data = add_service_count(data)
    data = add_has_addon(data)

    return data

def divide_features(data):
    numerical_features = (
        data
        .select_dtypes(
            include = "number"
        )
        .columns.tolist()
    )

    binary_features = (
        data
        .loc[:, data.nunique() == 2]
        .select_dtypes(
            include = ["str", "bool"]
        )
        .columns.tolist()
    )

    categorical_features = (
        data
        .loc[:, data.nunique() > 2]
        .select_dtypes(
            include = ["str", "category"]
        )
        .columns.tolist()
    )

    return numerical_features, binary_features, categorical_features