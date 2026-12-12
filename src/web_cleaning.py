"""Combine and clean the web events data (df_final_web_data pt_1 + pt_2).

Usage (from the repository root)::

    python src/web_cleaning.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEB_RAW_PATHS = [
    ROOT / "data" / "raw" / "df_final_web_data_pt_1.txt",
    ROOT / "data" / "raw" / "df_final_web_data_pt_2.txt",
]
WEB_CLEAN_PATH = ROOT / "data" / "clean" / "web_clean.csv"
ID_COLUMNS = ["client_id", "visitor_id", "visit_id"]
WEB_COLUMNS = ["client_id", "visitor_id", "visit_id", "process_step", "date_time"]
PROCESS_STEPS = ["start", "step_1", "step_2", "step_3", "confirm"]


def clean_web(raw_paths: list[Path] = WEB_RAW_PATHS, out_path: Path = WEB_CLEAN_PATH) -> pd.DataFrame:
    """Combine, clean and save the web events datasets."""
    # 1. Leer las dos partes (identificadores como texto) y unirlas
    id_types = {column: "string" for column in ID_COLUMNS}
    web = pd.concat([pd.read_csv(path, dtype=id_types) for path in raw_paths], ignore_index=True)
    rows_before = len(web)

    # 2. Eliminar solo los duplicados exactos (los pasos repetidos con otra hora se conservan)
    web = web.drop_duplicates()
    duplicates = rows_before - len(web)

    # 3. Convertir date_time a fecha y hora
    web["date_time"] = pd.to_datetime(web["date_time"], format="%Y-%m-%d %H:%M:%S")

    # 4. Comprobar que no hay nulos ni pasos desconocidos
    nulls = web[WEB_COLUMNS].isna().sum()
    if nulls.any():
        raise ValueError(f"Null values in web data: {nulls[nulls > 0].to_dict()}")
    if unknown_steps := set(web["process_step"]) - set(PROCESS_STEPS):
        raise ValueError(f"Unknown process_step values: {sorted(unknown_steps)}")

    # 5. Ordenar por cliente, visita y momento
    web = web.sort_values(["client_id", "visit_id", "date_time"]).reset_index(drop=True)[WEB_COLUMNS]

    # 6. Guardar el resultado
    out_path.parent.mkdir(parents=True, exist_ok=True)
    web.to_csv(out_path, index=False)

    print(f"Filas unidas: {rows_before:,}")
    print(f"Duplicados exactos eliminados: {duplicates:,}")
    print(f"Filas finales: {len(web):,}")
    print(f"Guardado en: {out_path}")

    return web


if __name__ == "__main__":
    clean_web()
