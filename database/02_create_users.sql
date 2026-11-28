
-- ==========================================
-- COLD CHAIN LOGISTICS
-- DATABASE USER CONFIGURATION
-- ==========================================

USE cold_chain_db;

-- 1. Create ingestion user
CREATE USER IF NOT EXISTS 'fde_ingest'@'localhost'
IDENTIFIED BY 'IngestPassword2026!';

-- 2. Grant database access to ingestion user
GRANT ALL PRIVILEGES ON cold_chain_db.*
TO 'fde_ingest'@'localhost';

-- 3. Create read-only AI agent user
CREATE USER IF NOT EXISTS 'fde_agent'@'localhost'
IDENTIFIED BY 'AgentPassword2026!';

-- 4. Grant read-only access
GRANT SELECT ON cold_chain_db.*
TO 'fde_agent'@'localhost';

-- 5. Verify user permissions
SHOW GRANTS FOR 'fde_ingest'@'localhost';

SHOW GRANTS FOR 'fde_agent'@'localhost';
