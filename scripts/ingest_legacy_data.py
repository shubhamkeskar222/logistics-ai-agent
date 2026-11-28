
from pathlib import Path
import os
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

# ==========================================
# 1. PATH RESOLUTION & ENVIRONMENT
# ==========================================

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent

load_dotenv(project_root / ".env")

data_path = (
    project_root
    / "data"
    / "raw"
    / "dynamic_supply_chain_logistics_dataset.csv"
)

db_host = os.getenv("SQL_SERVER_HOST", "localhost")
db_port = int(os.getenv("SQL_SERVER_PORT", "3306"))
db_name = os.getenv("SQL_DATABASE", "cold_chain_db")

# Dedicated data ingestion account
db_user = os.getenv("SQL_INGEST_USER")
db_password = os.getenv("SQL_INGEST_PASSWORD")

if not db_user or not db_password:
    raise ValueError(
        "Missing MySQL ingestion credentials in .env"
    )

if not data_path.exists():
    raise FileNotFoundError(
        f"CSV file not found: {data_path}"
    )


# ==========================================
# 2. LOAD RAW DATASET
# ==========================================

print(f"Loading CSV from: {data_path}")

df = pd.read_csv(data_path)

print(f"Total CSV records: {len(df)}")


# ==========================================
# 3. LEGACY COLUMN MAPPING
# ==========================================

legacy_mapping = {
    "timestamp": "TS_UTC",
    "vehicle_gps_latitude": "V_LAT",
    "vehicle_gps_longitude": "V_LON",
    "iot_temperature": "IOT_TEMP_VAL_C",
    "cargo_condition_status": "CGO_COND_CD",
    "risk_classification": "RISK_CLS_TXT",
    "delay_probability": "DELAY_PROB_DEC",
    "port_congestion_level": "PRT_CNG_LVL",
    "route_risk_level": "RT_RSK_IDX"
}

# Validate CSV columns

missing_columns = [
    col for col in legacy_mapping
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required CSV columns: {missing_columns}"
    )

# Select and rename columns

df_legacy = df[
    list(legacy_mapping.keys())
].rename(columns=legacy_mapping)

# Add ingestion flag

df_legacy["SYS_INGEST_FLAG"] = "Y"

# Convert timestamp

df_legacy["TS_UTC"] = pd.to_datetime(
    df_legacy["TS_UTC"],
    errors="coerce"
)


# ==========================================
# 4. MYSQL DATABASE CONNECTION
# ==========================================

print("Connecting to local MySQL database...")

database_url = URL.create(
    drivername="mysql+pymysql",
    username=db_user,
    password=db_password,
    host=db_host,
    port=db_port,
    database=db_name
)

engine = create_engine(
    database_url,
    pool_pre_ping=True
)


# ==========================================
# 5. INGEST DATA INTO MYSQL
# ==========================================

table_name = "TBL_SC_FLEET_HIST_RAW"

print(f"Ingesting records into {table_name}...")

try:

    with engine.begin() as connection:

        df_legacy.to_sql(
            name=table_name,
            con=connection,
            if_exists="append",
            index=False,
            chunksize=1000
        )

    print(
        "Legacy data ingestion completed successfully!"
    )

    print(f"Records ingested: {len(df_legacy)}")

    # Verify inserted records

    with engine.connect() as connection:

        result = connection.exec_driver_sql(
            f"SELECT COUNT(*) FROM `{table_name}`"
        )

        total_records = result.scalar()

        print(
            f"Total records in MySQL: {total_records}"
        )

except Exception as e:

    print(f"MySQL ingestion failed: {e}")
    raise

finally:

    engine.dispose()
