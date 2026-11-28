
-- ==========================================
-- COLD CHAIN LOGISTICS
-- FDE SECURITY & PERMISSIONS
-- Database: MySQL
-- ==========================================

USE cold_chain_db;


-- ==========================================
-- 1. CREATE DEDICATED AI AGENT USER
-- ==========================================

CREATE USER IF NOT EXISTS 'fde_agent'@'localhost'
IDENTIFIED BY 'shubham';


-- Reset password if the user already exists
ALTER USER 'fde_agent'@'localhost'
IDENTIFIED BY 'shubham';


-- ==========================================
-- 2. GRANT ACCESS ONLY TO SEMANTIC VIEW
-- ==========================================

GRANT SELECT
ON cold_chain_db.vw_active_fleet
TO 'fde_agent'@'localhost';


-- ==========================================
-- 3. VERIFY AGENT PERMISSIONS
-- ==========================================

SHOW GRANTS FOR 'fde_agent'@'localhost';


-- ==========================================
-- 4. TEST SEMANTIC VIEW ACCESS
-- ==========================================

SELECT *
FROM cold_chain_db.vw_active_fleet
LIMIT 5;


-- ==========================================
-- 5. VERIFY RAW TABLE ACCESS IS RESTRICTED
-- ==========================================

SHOW GRANTS FOR 'fde_agent'@'localhost';
