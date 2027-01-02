-- Model Calibration, Quantization & Drift Queries (mlops-feature-registry-ab-experimentation)
SELECT feature_set_version, ece_score, quant_mae, psi_drift
FROM feature_drift_experiments
WHERE promoted = 1
ORDER BY ece_score ASC;

SELECT promoted, COUNT(*) AS checkpoints, ROUND(AVG(psi_drift), 3) AS avg_psi
FROM feature_drift_experiments
GROUP BY promoted;

SELECT COUNT(*) AS drifted_runs
FROM feature_drift_experiments
WHERE psi_drift > 0.2;
