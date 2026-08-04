"""Offline Training Dataset Builder.

Assembles unified ML Training Dataset by joining historical batch features with raw labels (is_fraud).
"""

from pathlib import Path
import pandas as pd

from src.config import settings
from src.utils.logger import get_logger
from src.ml.ensemble import derive_transaction_features

logger = get_logger(__name__)

FEATURE_COLUMNS = [
    "trans_count_1m",
    "trans_count_5m",
    "trans_count_1h",
    "total_amount_1h",
    "avg_amount_1h",
    "avg_amount_24h",
    "stddev_amount_24h",
    "max_amount_24h",
    "trans_count_7d",
    "trans_count_30d",
    "avg_amount_30d",
    "max_amount_30d",
    "distinct_addr_7d",
    "days_since_last_trans",
    "TransactionAmt",
    "amount_ratio_30d",
    "is_amount_gt_30d_max",
]

TARGET_COLUMN = "is_fraud"


def prepare_training_dataset(
    csv_path: str | Path = settings.raw_csv_path,
    output_path: str | Path = settings.ml_dataset_path,
    sample_size: int = 50000,
) -> pd.DataFrame:
    """Prepares ML dataset using DuckDB Temporal Window Functions to prevent Lookahead Leakage."""
    import duckdb

    path_csv = Path(csv_path)
    logger.info(f"Loading raw transactions from '{path_csv}' (Sampling {sample_size:,} rows)...")
    if not path_csv.is_file():
        raise FileNotFoundError(f"Raw transaction CSV not found at: {path_csv}")

    csv_path_str = path_csv.as_posix()
    con = duckdb.connect(database=":memory:")

    # Step 1: Filter raw sample
    con.execute(f"""
        CREATE TEMP TABLE raw_sample AS
        SELECT
            CAST(TransactionID AS BIGINT) as TransactionID,
            CAST(isFraud AS INT) as is_fraud,
            CAST(card1 AS VARCHAR) as card_id,
            CAST(TransactionAmt AS DOUBLE) as TransactionAmt,
            CAST(TransactionDT AS DOUBLE) as TransactionDT,
            CAST(addr1 AS DOUBLE) as addr1,
            CAST(COALESCE(D4, 0.0) AS DOUBLE) as d4
        FROM read_csv_auto('{csv_path_str}')
        WHERE card1 IS NOT NULL
        LIMIT {sample_size};
    """)

    # Step 2: Calculate strictly historical rolling windows (zero lookahead leakage)
    df_joined = con.execute("""
        SELECT
            TransactionID,
            is_fraud,
            card_id,
            TransactionAmt,
            COUNT(TransactionID) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 60 PRECEDING AND CURRENT ROW
            ) AS trans_count_1m,
            COUNT(TransactionID) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 300 PRECEDING AND CURRENT ROW
            ) AS trans_count_5m,
            COUNT(TransactionID) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW
            ) AS trans_count_1h,
            ROUND(SUM(TransactionAmt) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW
            ), 2) AS total_amount_1h,
            ROUND(AVG(TransactionAmt) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW
            ), 2) AS avg_amount_1h,
            ROUND(AVG(TransactionAmt) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW
            ), 2) AS avg_amount_24h,
            ROUND(COALESCE(STDDEV_SAMP(TransactionAmt) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW
            ), 0.0), 2) AS stddev_amount_24h,
            ROUND(MAX(TransactionAmt) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW
            ), 2) AS max_amount_24h,
            COUNT(TransactionID) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 604800 PRECEDING AND CURRENT ROW
            ) AS trans_count_7d,
            COUNT(TransactionID) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 2592000 PRECEDING AND CURRENT ROW
            ) AS trans_count_30d,
            AVG(TransactionAmt) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 2592000 PRECEDING AND CURRENT ROW
            ) AS avg_amount_30d,
            MAX(TransactionAmt) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 2592000 PRECEDING AND CURRENT ROW
            ) AS max_amount_30d,
            COUNT(addr1) OVER (
                PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN 604800 PRECEDING AND CURRENT ROW
            ) AS distinct_addr_7d,
            d4 AS days_since_last_trans
        FROM raw_sample;
    """).df()
    con.close()

    df_joined["amount_ratio_30d"], df_joined["is_amount_gt_30d_max"] = derive_transaction_features(
        df_joined["TransactionAmt"], df_joined["avg_amount_30d"], df_joined["max_amount_30d"]
    )

    for col in FEATURE_COLUMNS:
        if col in df_joined.columns:
            df_joined[col] = df_joined[col].fillna(0.0)

    final_cols = ["card_id", "TransactionID", TARGET_COLUMN] + FEATURE_COLUMNS
    df_final = df_joined[final_cols].drop_duplicates(subset=["TransactionID"])

    path_output = Path(output_path)
    path_output.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(path_output, index=False)

    fraud_count = int(df_final[TARGET_COLUMN].sum())
    fraud_ratio = (fraud_count / len(df_final)) * 100 if len(df_final) > 0 else 0.0
    logger.info(f"Training Dataset saved to '{path_output}'")
    logger.info(f"   Total Samples: {len(df_final):,} rows")
    logger.info(f"   Fraud Labels: {fraud_count:,} ({fraud_ratio:.2f}%)")
    logger.info(f"   Feature Columns ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")

    return df_final


if __name__ == "__main__":
    logger.info("Preparing ML training dataset...")
    prepare_training_dataset()
