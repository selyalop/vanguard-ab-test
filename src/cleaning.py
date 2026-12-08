import pandas as pd

VANGUARD_MAX_TENURE_YEARS = 42
GENDER_LABELS = {"M": "Male", "F": "Female", "U": "Unknown", "X": "Unknown"}
INTEGER_COLUMNS = ["clnt_tenure_yr", "clnt_tenure_mnth", "num_accts", "calls_6_mnth", "logons_6_mnth"]


def clean_demo(demo_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the client demographics dataset (df_final_demo)."""
    demo = demo_raw.copy()

    # 1. Eliminar clientes sin ningún dato demográfico
    demographic_columns = demo.columns.drop("client_id")
    demo = demo.dropna(subset=demographic_columns, how="all")

    # 2. Recodificar gendr con GENDER_LABELS
    demo["gendr"] = demo["gendr"].map(GENDER_LABELS)

    # 3. Crear la columna tenure_is_valid
    tenure_exceeds_age = demo["clnt_tenure_yr"] > demo["clnt_age"]
    tenure_exceeds_company_age = demo["clnt_tenure_yr"] > VANGUARD_MAX_TENURE_YEARS
    demo["tenure_is_valid"] = ~(tenure_exceeds_age | tenure_exceeds_company_age)

    # 4. Pasar a entero las columnas de INTEGER_COLUMNS
    demo[INTEGER_COLUMNS] = demo[INTEGER_COLUMNS].astype(int)

    return demo