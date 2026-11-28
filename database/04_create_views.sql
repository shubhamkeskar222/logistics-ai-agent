
-- ==========================================
-- COLD CHAIN LOGISTICS
-- SEMANTIC VIEW
-- ==========================================

USE cold_chain_db;

CREATE OR REPLACE VIEW vw_active_fleet AS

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


-- Verify semantic view

SHOW FULL TABLES;

-- Test the view

SELECT *
FROM vw_active_fleet
LIMIT 5;
