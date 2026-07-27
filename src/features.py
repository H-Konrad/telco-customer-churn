def divide_features(
        data,
        data_types
    ):
    numerical_features = (
        data
        .select_dtypes(
            include = data_types["numerical"]
        )
        .drop(
            columns = [
                "Churn"
            ]
        )
        .columns.tolist()
    )

    binary_features = (
        data
        .loc[:, data.nunique() == 2]
        .select_dtypes(
            include = data_types["binary"]
        )
        .columns.tolist()
    )

    categorical_features = (
        data
        .loc[:, data.nunique() > 2]
        .select_dtypes(
            include = data_types["categorical"]
        )
        .columns.tolist()
    )

    return numerical_features, binary_features, categorical_features