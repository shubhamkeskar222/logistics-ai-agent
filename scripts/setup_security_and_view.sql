
-- ==========================================================
-- COLD CHAIN LOGISTICS
-- FDE SECURITY & SEMANTIC LAYER
-- Database: MySQL
-- ==========================================================

USE cold_chain_db;


-- ==========================================================
-- 1. CREATE SEMANTIC VIEW
-- ==========================================================

CREATE OR REPLACE VIEW vw_active_fleet
AS
SELECT

    RECORD_ID AS record_id,

    TS_UTC AS timestamp,

    V_LAT AS latitude,

    V_LON AS longitude,

    CAST(IOT_TEMP_VAL_C AS DECIMAL(6,2))
        AS current_temperature_c,

    CGO_COND_CD AS cargo_condition_code,

    RISK_CLS_TXT AS risk_classification,

    DELAY_PROB_DEC AS delay_probability,

    PRT_CNG_LVL AS port_congestion_level,

    RT_RSK_IDX AS route_risk_index

FROM TBL_SC_FLEET_HIST_RAW;


-- ==========================================================
-- 2. CREATE DEDICATED READ-ONLY AGENT USER
-- ==========================================================

CREATE USER IF NOT EXISTS 'fde_agent'@'localhost'
IDENTIFIED BY 'AgentPassword2026!';


-- ==========================================================
-- 3. REMOVE PREVIOUS BROAD PRIVILEGES
-- ==========================================================

REVOKE ALL PRIVILEGES, GRANT OPTION
FROM 'fde_agent'@'localhost';


-- ==========================================================
-- 4. GRANT ACCESS ONLY TO THE SEMANTIC VIEW
-- ==========================================================

GRANT SELECT
ON cold_chain_db.vw_active_fleet
TO 'fde_agent'@'localhost';


-- ==========================================================
-- 5. VERIFY AGENT PERMISSIONS
-- ==========================================================

SHOW GRANTS FOR 'fde_agent'@'localhost';


-- ==========================================================
-- 6. VERIFY SEMANTIC VIEW
-- ==========================================================

SELECT *
FROM vw_active_fleet
LIMIT 10;
