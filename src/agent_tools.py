
import os
import re
import json
import requests

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text, URL

from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# 1. ENVIRONMENT CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")


# ============================================================
# 2. MYSQL DATABASE CONNECTION
# ============================================================

DB_HOST = os.getenv("SQL_SERVER_HOST", "localhost")
DB_PORT = int(os.getenv("SQL_SERVER_PORT", "3306"))
DB_NAME = os.getenv("SQL_DATABASE", "cold_chain_db")

DB_USER = os.getenv("SQL_AGENT_USER", "fde_agent")
DB_PASSWORD = os.getenv("SQL_AGENT_PASSWORD")

if not DB_PASSWORD:
    raise ValueError("Missing SQL_AGENT_PASSWORD in .env")

DATABASE_URL = URL.create(
    drivername="mysql+pymysql",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=3600,
    pool_size=5,
    max_overflow=5,
    pool_timeout=30
)

print("MySQL connection configured successfully.")


# ============================================================
# 3. CHROMADB + BGE-M3 INITIALIZATION
# ============================================================

EMBEDDING_MODEL = os.getenv(
    "Local_Embedding_Model",
    "BAAI/bge-m3"
).strip()

CHROMA_PATH = Path(
    os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
)

if not CHROMA_PATH.is_absolute():
    CHROMA_PATH = PROJECT_ROOT / CHROMA_PATH

COLLECTION_NAME = "cold-chain-sop"

print(f"Loading embedding model: {EMBEDDING_MODEL}")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_PATH)
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

print("ChromaDB connected successfully.")


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def json_serializer(value):
    """
    Convert database values into JSON-compatible values.
    """

    if isinstance(value, Decimal):
        return float(value)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    return str(value)


def safe_float(value):
    """
    Safely convert a value into a float.
    Returns None when the value is missing or invalid.
    """

    if value is None:
        return None

    try:
        result = float(value)

        if not result == result:
            return None

        if result in (float("inf"), float("-inf")):
            return None

        return result

    except (ValueError, TypeError):
        return None


def safe_numeric_string(value):
    """
    Convert a numeric string into a float.
    """

    if value is None:
        return None

    try:
        cleaned_value = str(value).strip()

        if not re.fullmatch(
            r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)",
            cleaned_value
        ):
            return None

        return float(cleaned_value)

    except (ValueError, TypeError):
        return None


def classify_record(record):
    """
    Perform deterministic risk classification for one record.

    These recommendations are advisory and are not executed.
    """

    temperature = safe_float(
        record.get("current_temperature_c")
    )

    delay_probability = safe_float(
        record.get("delay_probability")
    )

    congestion = safe_numeric_string(
        record.get("port_congestion_level")
    )

    risk_classification = str(
        record.get("risk_classification") or ""
    ).strip().lower()

    risk_flags = []
    recommended_actions = []

    # --------------------------------------------------------
    # TEMPERATURE CHECK
    # --------------------------------------------------------

    if temperature is not None:

        if temperature > 4.0:

            risk_flags.append("TEMPERATURE_ABOVE_4C")

            recommended_actions.append(
                "Temperature reading is above 4°C. "
                "Review the applicable SOP high-temperature "
                "response and cooling-system procedure."
            )

        elif temperature < 0.0:

            risk_flags.append("TEMPERATURE_BELOW_0C")

            recommended_actions.append(
                "Temperature reading is below 0°C. "
                "Verify the sensor reading and consult the "
                "SOP before deciding on corrective action."
            )

    # --------------------------------------------------------
    # HIGH-RISK ESCALATION CHECK
    # --------------------------------------------------------

    if (
        risk_classification == "high risk"
        and delay_probability is not None
        and delay_probability > 0.65
    ):

        risk_flags.append("HIGH_RISK_ESCALATION")

        recommended_actions.append(
            "This record meets the configured high-risk "
            "escalation criteria. Review the Tier 2 Logistics "
            "Manager escalation procedure."
        )

    # --------------------------------------------------------
    # PORT CONGESTION CHECK
    # --------------------------------------------------------

    if congestion is not None and congestion > 7.0:

        risk_flags.append("HIGH_PORT_CONGESTION")

        recommended_actions.append(
            "This record meets the configured port congestion "
            "threshold. Review the applicable SOP diversion "
            "procedure for Inland Empire Overflow Depot "
            "(San Bernardino)."
        )

    # --------------------------------------------------------
    # FINAL RISK STATUS
    # --------------------------------------------------------

    if risk_flags:
        risk_status = "RISK_DETECTED"
    else:
        risk_status = "NO_CONFIGURED_RISK_DETECTED"

    return {
        "risk_status": risk_status,
        "risk_flags": risk_flags,
        "recommended_actions": recommended_actions
    }


# ============================================================
# 5. TOOL 1: FLEET-WIDE RISK ANALYSIS
# ============================================================

@tool
def analyze_fleet_risks() -> str:
    """
    Analyze the complete fleet telemetry dataset.

    Returns:
    - Fleet-wide risk counts.
    - Fleet-wide overlap counts between risk categories.
    - Up to 10 matching telemetry records.
    - Per-record risk flags.
    - Per-record recommended actions.

    Fleet-wide counts and sample counts are separate.
    """

    try:

        # ----------------------------------------------------
        # A. FLEET-WIDE AGGREGATE QUERY
        # ----------------------------------------------------

        summary_sql = text("""
            SELECT

                COUNT(*) AS total_records,

                -- Temperature below 0°C.
                COALESCE(SUM(
                    CASE
                        WHEN current_temperature_c < 0
                        THEN 1 ELSE 0
                    END
                ), 0) AS temperature_below_zero_records,

                -- Temperature above 4°C.
                COALESCE(SUM(
                    CASE
                        WHEN current_temperature_c > 4
                        THEN 1 ELSE 0
                    END
                ), 0) AS temperature_above_four_records,

                -- All temperature breaches.
                COALESCE(SUM(
                    CASE
                        WHEN current_temperature_c < 0
                          OR current_temperature_c > 4
                        THEN 1 ELSE 0
                    END
                ), 0) AS temperature_breach_records,

                -- High-risk escalation records.
                COALESCE(SUM(
                    CASE
                        WHEN LOWER(TRIM(risk_classification))
                             = 'high risk'
                         AND delay_probability > 0.65
                        THEN 1 ELSE 0
                    END
                ), 0) AS high_risk_escalation_records,

                -- High-risk records AND temperature above 4°C.
                COALESCE(SUM(
                    CASE
                        WHEN LOWER(TRIM(risk_classification))
                             = 'high risk'
                         AND delay_probability > 0.65
                         AND current_temperature_c > 4
                        THEN 1 ELSE 0
                    END
                ), 0) AS high_risk_temperature_above_four_records,

                -- High-risk records AND temperature below 0°C.
                COALESCE(SUM(
                    CASE
                        WHEN LOWER(TRIM(risk_classification))
                             = 'high risk'
                         AND delay_probability > 0.65
                         AND current_temperature_c < 0
                        THEN 1 ELSE 0
                    END
                ), 0) AS high_risk_temperature_below_zero_records,

                -- High-risk records AND port congestion above 7.
                COALESCE(SUM(
                    CASE
                        WHEN LOWER(TRIM(risk_classification))
                             = 'high risk'
                         AND delay_probability > 0.65
                         AND
                            CASE
                                WHEN TRIM(
                                    COALESCE(port_congestion_level, '')
                                ) REGEXP
                                '^[+-]?[0-9]+([.][0-9]+)?$'

                                THEN CAST(
                                    TRIM(port_congestion_level)
                                    AS DECIMAL(10,3)
                                )

                                ELSE NULL
                            END > 7.0

                        THEN 1 ELSE 0
                    END
                ), 0) AS high_risk_port_congestion_records,

                -- Total records with port congestion above 7.
                COALESCE(SUM(
                    CASE
                        WHEN
                            CASE
                                WHEN TRIM(
                                    COALESCE(port_congestion_level, '')
                                ) REGEXP
                                '^[+-]?[0-9]+([.][0-9]+)?$'

                                THEN CAST(
                                    TRIM(port_congestion_level)
                                    AS DECIMAL(10,3)
                                )

                                ELSE NULL
                            END > 7.0

                        THEN 1 ELSE 0
                    END
                ), 0) AS port_congestion_records,

                -- Records having at least one configured risk.
                COALESCE(SUM(
                    CASE
                        WHEN
                            (
                                current_temperature_c < 0
                                OR current_temperature_c > 4
                            )

                            OR

                            (
                                LOWER(TRIM(risk_classification))
                                = 'high risk'
                                AND delay_probability > 0.65
                            )

                            OR

                            (
                                CASE
                                    WHEN TRIM(
                                        COALESCE(port_congestion_level, '')
                                    ) REGEXP
                                    '^[+-]?[0-9]+([.][0-9]+)?$'

                                    THEN CAST(
                                        TRIM(port_congestion_level)
                                        AS DECIMAL(10,3)
                                    )

                                    ELSE NULL
                                END > 7.0
                            )

                        THEN 1 ELSE 0
                    END
                ), 0) AS records_with_any_risk

            FROM vw_active_fleet
        """)

        # ----------------------------------------------------
        # B. RETRIEVE UP TO 10 MATCHING RECORDS
        # ----------------------------------------------------

        detail_sql = text("""
            SELECT

                record_id,
                timestamp,
                latitude,
                longitude,
                current_temperature_c,
                risk_classification,
                delay_probability,
                port_congestion_level,
                route_risk_index

            FROM vw_active_fleet

            WHERE

                (
                    current_temperature_c < 0
                    OR current_temperature_c > 4
                )

                OR

                (
                    LOWER(TRIM(risk_classification)) = 'high risk'
                    AND delay_probability > 0.65
                )

                OR

                (
                    CASE
                        WHEN TRIM(
                            COALESCE(port_congestion_level, '')
                        ) REGEXP
                        '^[+-]?[0-9]+([.][0-9]+)?$'

                        THEN CAST(
                            TRIM(port_congestion_level)
                            AS DECIMAL(10,3)
                        )

                        ELSE NULL
                    END > 7.0
                )

            ORDER BY

                CASE
                    WHEN current_temperature_c > 4
                    THEN 1 ELSE 0
                END DESC,

                CASE
                    WHEN LOWER(TRIM(risk_classification)) = 'high risk'
                     AND delay_probability > 0.65
                    THEN 1 ELSE 0
                END DESC,

                CASE
                    WHEN current_temperature_c < 0
                    THEN 1 ELSE 0
                END DESC,

                delay_probability DESC

            LIMIT 10
        """)

        # ----------------------------------------------------
        # C. EXECUTE QUERIES
        # ----------------------------------------------------

        with engine.connect() as connection:

            summary_result = connection.execute(
                summary_sql
            ).mappings().one()

            detail_result = connection.execute(
                detail_sql
            ).mappings().fetchall()

        # ----------------------------------------------------
        # D. CONVERT FLEET SUMMARY
        # ----------------------------------------------------

        summary = {
            key: int(value or 0)
            for key, value in summary_result.items()
        }

        # ----------------------------------------------------
        # E. CLASSIFY EACH RETURNED RECORD
        # ----------------------------------------------------

        matching_records = []

        for row in detail_result:

            record = dict(row)

            classification = classify_record(record)

            record.update(classification)

            matching_records.append(record)

        # ----------------------------------------------------
        # F. BUILD SAMPLE METRICS
        # ----------------------------------------------------

        sample_temperature_breaches = sum(
            1
            for record in matching_records
            if (
                "TEMPERATURE_ABOVE_4C" in record["risk_flags"]
                or "TEMPERATURE_BELOW_0C" in record["risk_flags"]
            )
        )

        sample_high_risk_escalations = sum(
            1
            for record in matching_records
            if "HIGH_RISK_ESCALATION" in record["risk_flags"]
        )

        sample_port_congestion = sum(
            1
            for record in matching_records
            if "HIGH_PORT_CONGESTION" in record["risk_flags"]
        )

        # ----------------------------------------------------
        # G. CALCULATE FLEET-WIDE OVERLAP ANALYSIS
        # ----------------------------------------------------

        high_risk_count = summary[
            "high_risk_escalation_records"
        ]

        high_risk_above_four = summary[
            "high_risk_temperature_above_four_records"
        ]

        high_risk_below_zero = summary[
            "high_risk_temperature_below_zero_records"
        ]

        high_risk_high_congestion = summary[
            "high_risk_port_congestion_records"
        ]

        if high_risk_count > 0:

            all_high_risk_above_4c = (
                high_risk_above_four == high_risk_count
            )

        else:

            all_high_risk_above_4c = None

        # ----------------------------------------------------
        # H. FINAL TOOL RESPONSE
        # ----------------------------------------------------

        output = {

            "analysis_status": "success",

            "analysis_scope": {

                "fleet_wide_records_analyzed": summary[
                    "total_records"
                ],

                "sample_records_returned": len(
                    matching_records
                ),

                "sample_record_limit": 10

            },

            "fleet_wide_summary": summary,

            # These overlap counts are calculated directly
            # from the complete database view using SQL.
            "high_risk_overlap_analysis": {

                "high_risk_escalation_records": high_risk_count,

                "high_risk_temperature_above_four_records":
                    high_risk_above_four,

                "high_risk_temperature_below_zero_records":
                    high_risk_below_zero,

                "high_risk_port_congestion_records":
                    high_risk_high_congestion,

                "all_high_risk_records_above_4c":
                    all_high_risk_above_4c

            },

            "returned_sample_summary": {

                "temperature_breach_records":
                    sample_temperature_breaches,

                "high_risk_escalation_records":
                    sample_high_risk_escalations,

                "port_congestion_records":
                    sample_port_congestion

            },

            "matching_records": matching_records,

            "important_notes": [

                "Fleet-wide summary counts are calculated "
                "across the complete database view.",

                "High-risk overlap counts are calculated "
                "directly in SQL across the complete dataset.",

                "Never infer fleet-wide overlap from the "
                "limited sample records.",

                "Returned sample counts describe only the "
                "records included in matching_records.",

                "At most 10 matching records are returned.",

                "Temperature values are reported as "
                "current_temperature_c. Their physical sensor "
                "meaning must be verified before describing "
                "them as cargo temperature.",

                "The configured temperature range is 0°C to 4°C.",

                "A reading above 4°C has a configured "
                "high-temperature response.",

                "A reading below 0°C is flagged for review. "
                "Its corrective action must be confirmed "
                "against the SOP.",

                "High-risk escalation requires High Risk "
                "classification AND delay probability above 0.65.",

                "Port congestion is flagged when its numeric "
                "value is above 7.0.",

                "Delay probability is not an ETA delay in hours.",

                "Record IDs are used because a separate "
                "vehicle ID is unavailable.",

                "Recommendations are advisory. No operational "
                "action is executed by this tool."

            ]

        }

        return json.dumps(
            output,
            default=json_serializer,
            indent=2
        )

    except Exception as e:

        return json.dumps({

            "analysis_status": "failed",

            "error": str(e)

        })


# ============================================================
# 6. TOOL 2: MYSQL TELEMETRY QUERY
# ============================================================

@tool
def query_telemetry_db(sql_query: str) -> str:
    """
    Retrieve specific telemetry records from MySQL.

    Only SELECT queries against vw_active_fleet are allowed.

    Maximum result size: 10 records.

    Use analyze_fleet_risks for fleet-wide analysis.
    """

    if not sql_query or not sql_query.strip():

        return "SECURITY BLOCK: SQL query cannot be empty."

    normalized_query = sql_query.strip()

    # --------------------------------------------------------
    # A. LIMIT QUERY LENGTH
    # --------------------------------------------------------

    if len(normalized_query) > 4000:

        return "SECURITY BLOCK: SQL query is too long."

    # --------------------------------------------------------
    # B. ALLOW ONLY SELECT
    # --------------------------------------------------------

    if not re.match(
        r"^SELECT\b",
        normalized_query,
        re.IGNORECASE
    ):

        return "SECURITY BLOCK: Only SELECT queries are permitted."

    # --------------------------------------------------------
    # C. BLOCK MULTIPLE STATEMENTS
    # --------------------------------------------------------

    if ";" in normalized_query:

        return "SECURITY BLOCK: Multiple SQL statements are not permitted."

    # --------------------------------------------------------
    # D. BLOCK SQL COMMENTS
    # --------------------------------------------------------

    if re.search(
        r"--|#|/\*|\*/",
        normalized_query
    ):

        return "SECURITY BLOCK: SQL comments are not permitted."

    # --------------------------------------------------------
    # E. BLOCK RESTRICTED SQL OPERATIONS
    # --------------------------------------------------------

    restricted_patterns = [
        r"\bJOIN\b",
        r"\bUNION\b",
        r"\bWITH\b",
        r"\bINSERT\b",
        r"\bUPDATE\b",
        r"\bDELETE\b",
        r"\bDROP\b",
        r"\bALTER\b",
        r"\bCREATE\b",
        r"\bTRUNCATE\b",
        r"\bREPLACE\b",
        r"\bINTO\b",
        r"\bOUTFILE\b",
        r"\bDUMPFILE\b",
        r"\bFOR\s+UPDATE\b",
        r"\bLOCK\s+TABLES\b",
        r"\bSLEEP\s*\(",
        r"\bBENCHMARK\s*\(",
        r"\bLOAD_FILE\s*\(",
        r"\bGET_LOCK\s*\(",
        r"\bRELEASE_LOCK\s*\(",
        r"\bINFORMATION_SCHEMA\b",
        r"\bPERFORMANCE_SCHEMA\b",
        r"\bSYS\.",
        r"\bMYSQL\.",
        r"@@",
        r"@[a-zA-Z_]"
    ]

    for pattern in restricted_patterns:

        if re.search(
            pattern,
            normalized_query,
            re.IGNORECASE
        ):

            return (
                "SECURITY BLOCK: Restricted SQL operation "
                "or database access pattern."
            )

    # --------------------------------------------------------
    # F. REQUIRE THE APPROVED VIEW
    # --------------------------------------------------------

    from_matches = re.findall(
        r"\bFROM\s+([a-zA-Z_][a-zA-Z0-9_]*)",
        normalized_query,
        re.IGNORECASE
    )

    if len(from_matches) != 1:

        return (
            "SECURITY BLOCK: Query must use exactly "
            "one approved database view."
        )

    if from_matches[0].lower() != "vw_active_fleet":

        return "SECURITY BLOCK: Use vw_active_fleet only."

    # --------------------------------------------------------
    # G. BLOCK SUBQUERIES
    # --------------------------------------------------------

    if re.search(
        r"\(\s*SELECT\b",
        normalized_query,
        re.IGNORECASE
    ):

        return "SECURITY BLOCK: Subqueries are not permitted."

    # --------------------------------------------------------
    # H. BLOCK ADDITIONAL TABLE REFERENCES
    # --------------------------------------------------------

    if re.search(
        r",\s*[a-zA-Z_][a-zA-Z0-9_]*\s*(?:WHERE|JOIN|ON|$)",
        normalized_query,
        re.IGNORECASE
    ):

        return "SECURITY BLOCK: Multiple table references are not permitted."

    # --------------------------------------------------------
    # I. ENFORCE MAXIMUM 10 ROWS
    # --------------------------------------------------------

    limit_match = re.search(
        r"\bLIMIT\s+(\d+)\s*$",
        normalized_query,
        re.IGNORECASE
    )

    if limit_match:

        requested_limit = int(limit_match.group(1))

        if requested_limit > 10:

            normalized_query = re.sub(
                r"\bLIMIT\s+\d+\s*$",
                "LIMIT 10",
                normalized_query,
                flags=re.IGNORECASE
            )

        elif requested_limit < 1:

            return "SECURITY BLOCK: LIMIT must be at least 1."

    else:

        normalized_query += " LIMIT 10"

    # --------------------------------------------------------
    # J. EXECUTE APPROVED QUERY
    # --------------------------------------------------------

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text(normalized_query)
            )

            columns = list(result.keys())

            rows = result.fetchmany(11)

        if not rows:

            return "No telemetry records matched the query."

        # Defensive limit.
        rows = rows[:10]

        output = {

            "query_status": "success",

            "records_returned": len(rows),

            "records_limit": 10,

            "columns": columns,

            "records": [
                dict(row._mapping)
                for row in rows
            ]

        }

        return json.dumps(
            output,
            default=json_serializer,
            indent=2
        )

    except Exception as e:

        return json.dumps({

            "query_status": "failed",

            "error": str(e)

        })


# ============================================================
# 7. TOOL 3: LIVE CORRIDOR WEATHER
# ============================================================

@tool
def fetch_corridor_conditions(
    latitude: float,
    longitude: float
) -> str:
    """
    Fetch current external weather conditions
    using geographic coordinates.

    Returns external temperature and wind speed.

    External weather temperature is not cargo temperature.
    """

    try:

        # ----------------------------------------------------
        # A. VALIDATE GPS COORDINATES
        # ----------------------------------------------------

        if not -90 <= latitude <= 90:

            return "Invalid latitude. Must be between -90 and 90."

        if not -180 <= longitude <= 180:

            return "Invalid longitude. Must be between -180 and 180."

        # ----------------------------------------------------
        # B. CALL OPEN-METEO API
        # ----------------------------------------------------

        url = "https://api.open-meteo.com/v1/forecast"

        params = {

            "latitude": latitude,

            "longitude": longitude,

            "current": "temperature_2m,wind_speed_10m",

            "timezone": "auto"

        }

        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        payload = response.json()

        weather = payload.get("current")

        if not weather:

            return "Current weather data is unavailable."

        # ----------------------------------------------------
        # C. EXTRACT WEATHER VALUES
        # ----------------------------------------------------

        external_temperature = safe_float(
            weather.get("temperature_2m")
        )

        wind_speed = safe_float(
            weather.get("wind_speed_10m")
        )

        if external_temperature is None:

            return "External temperature data is unavailable."

        if wind_speed is None:

            return "Wind speed data is unavailable."

        # ----------------------------------------------------
        # D. ILLUSTRATIVE WEATHER RISK HEURISTIC
        # ----------------------------------------------------

        if wind_speed > 10.0:

            weather_status = "Potential Weather Disruption"

            weather_risk_score = 8.5

        else:

            weather_status = "Normal Wind Conditions"

            weather_risk_score = 2.5

        # ----------------------------------------------------
        # E. RETURN WEATHER INFORMATION
        # ----------------------------------------------------

        output = {

            "weather_status": "success",

            "gps_coordinates": {

                "latitude": latitude,

                "longitude": longitude

            },

            "external_temperature_c": external_temperature,

            "wind_speed_kmh": wind_speed,

            "weather_condition": weather_status,

            "illustrative_wind_risk_score": weather_risk_score,

            "important_note": (
                "The wind-based score is an illustrative "
                "heuristic, not a validated logistics risk model. "
                "External weather temperature is not cargo "
                "temperature."
            )

        }

        return json.dumps(
            output,
            indent=2
        )

    except requests.exceptions.Timeout:

        return "Weather API Error: Request timed out."

    except requests.exceptions.RequestException as e:

        return f"Weather API Communication Failure: {str(e)}"

    except Exception as e:

        return f"Unexpected Weather Tool Error: {str(e)}"


# ============================================================
# 8. TOOL 4: CHROMADB SOP RETRIEVAL
# ============================================================

@tool
def search_compliance_sop(query: str) -> str:
    """
    Search cold-chain compliance SOP documents
    stored in ChromaDB.

    Retrieves relevant compliance procedures,
    temperature rules, escalation rules and
    rerouting instructions.
    """

    try:

        if not query or not query.strip():

            return "Please provide a valid SOP search query."

        # ----------------------------------------------------
        # A. SEARCH SOP DOCUMENTS
        # ----------------------------------------------------

        matched_docs = retriever.invoke(query)

        if not matched_docs:

            return "No matching compliance clauses found."

        # ----------------------------------------------------
        # B. FORMAT RETRIEVED SOP CHUNKS
        # ----------------------------------------------------

        formatted_context = []

        for doc in matched_docs:

            source_file = doc.metadata.get(
                "source_file",
                "SOP"
            )

            file_format = doc.metadata.get(
                "file_format",
                "RAW"
            )

            formatted_context.append(

                f"[Source: {source_file} | Format: {file_format}]\n"
                f"{doc.page_content}"

            )

        # ----------------------------------------------------
        # C. RETURN RETRIEVED CONTEXT
        # ----------------------------------------------------

        return (
            "--- COMPLIANCE SOP CONTEXT ---\n\n"
            + "\n\n".join(formatted_context)
            + "\n\n------------------------------"
        )

    except Exception as e:

        return f"ChromaDB Retrieval Error: {str(e)}"


# ============================================================
# 9. REGISTER LANGGRAPH TOOLS
# ============================================================

fde_tools = [

    analyze_fleet_risks,

    query_telemetry_db,

    fetch_corridor_conditions,

    search_compliance_sop

]

print("\nFDE tools registered successfully:")

for agent_tool in fde_tools:

    print(f"- {agent_tool.name}")


# ============================================================
# 10. LOCAL TOOL VERIFICATION
# ============================================================

if __name__ == "__main__":

    print("\n========== TOOL VERIFICATION ==========")

    # --------------------------------------------------------
    # TEST 1: FLEET-WIDE RISK ANALYSIS
    # --------------------------------------------------------

    print("\n--- FLEET RISK ANALYSIS ---")

    fleet_result = analyze_fleet_risks.invoke({})

    print(fleet_result)

    # --------------------------------------------------------
    # TEST 2: INDIVIDUAL TELEMETRY QUERY
    # --------------------------------------------------------

    print("\n--- MYSQL TELEMETRY ---")

    telemetry_result = query_telemetry_db.invoke({

        "sql_query": """
            SELECT
                record_id,
                latitude,
                longitude,
                current_temperature_c,
                risk_classification,
                delay_probability
            FROM vw_active_fleet
            ORDER BY delay_probability DESC
            LIMIT 2
        """

    })

    print(telemetry_result)

    # --------------------------------------------------------
    # TEST 3: SOP RETRIEVAL
    # --------------------------------------------------------

    print("\n--- CHROMADB SOP RETRIEVAL ---")

    sop_result = search_compliance_sop.invoke({

        "query": "High risk shipment escalation procedures"

    })

    print(sop_result)

    # --------------------------------------------------------
    # TEST 4: WEATHER API
    # --------------------------------------------------------

    print("\n--- WEATHER API ---")

    weather_result = fetch_corridor_conditions.invoke({

        "latitude": 34.0522,

        "longitude": -118.2437

    })

    print(weather_result)

    print("\n========== VERIFICATION COMPLETE ==========")
