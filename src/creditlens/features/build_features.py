"""Point-in-time-correct feature engineering over the multi-table dataset.

Implemented in DuckDB SQL rather than naive pandas groupbys on purpose: the
monthly-balance tables (bureau_balance, POS_CASH_balance, credit_card_balance,
installments_payments) run into the low millions of rows even at this
project's modest applicant count, and a pandas `.apply` per-group aggregation
over that many rows is the single most common place this kind of project
grinds to a halt. DuckDB pushes the aggregation down as columnar, vectorized
SQL directly over the Polars/Arrow frames with no row-by-row Python.

Point-in-time correctness: every relative-time column in this dataset
(DAYS_CREDIT, MONTHS_BALANCE, DAYS_INSTALMENT, ...) is defined relative to
*that applicant's own* APPLICATION_DATE and is <= 0 by construction (see
creditlens.data.synth) -- i.e. "as of the decision date" is already the
native time axis, so windowing is a plain `>= -N*30` filter, not a join
against a separate event-time table. build_features() asserts this invariant
on every source table before aggregating so a future change to the data
generator (or a swap to real Kaggle data through loaders.py) can't silently
introduce a future leak. See docs/LEAKAGE.md.
"""
from __future__ import annotations

import duckdb
import polars as pl

WINDOWS_DAYS = {"3m": 90, "6m": 180, "12m": 365}


def _assert_past_only(df: pl.DataFrame, col: str, table: str) -> None:
    if df.is_empty():
        return
    max_val = df[col].max()
    if max_val is not None and max_val > 0:
        raise ValueError(
            f"Point-in-time violation: {table}.{col} has values > 0 "
            f"(max={max_val}). Relative-time columns must be <= 0 "
            "(strictly in the applicant's past) or a decision-date feature "
            "could see the future. See docs/LEAKAGE.md."
        )


def build_features(tables: dict[str, pl.DataFrame], enforce_point_in_time: bool = True) -> pl.DataFrame:
    """`enforce_point_in_time=False` reproduces the pre-fix bug (includes
    not-yet-due instalments in the aggregates) and exists only so
    src/creditlens/eval/leakage_experiment.py can quantify the impact of the
    bug documented in docs/LEAKAGE.md #1. Never set it to False outside that
    script."""
    app = tables["application"]
    bureau = tables["bureau"]
    bureau_balance = tables["bureau_balance"]
    prev = tables["previous_application"]
    pos = tables["pos_cash_balance"]
    inst = tables["installments_payments"]
    cc = tables["credit_card_balance"]

    # NOTE: bureau.DAYS_CREDIT, previous_application.DAYS_DECISION,
    # bureau_balance/POS_CASH/credit_card MONTHS_BALANCE are loan-origination
    # or already-elapsed-month markers -- always <= 0 by construction (you
    # can't originate a loan, or have "banked" a month of balance history,
    # that hasn't happened yet), so we assert on them directly.
    #
    # installments_payments.DAYS_INSTALMENT is different: it's a *scheduled
    # due date* for an instalment on a still-open previous loan, and ~10% of
    # rows in this dataset are scheduled after the current application's
    # decision date (the previous loan was still being paid off). Those rows
    # are legitimate raw data, but including them in "late payment" style
    # aggregates would leak knowledge of a payment that, as of the decision
    # date, had not happened yet -- so we filter them at the join, not the
    # source table. See docs/LEAKAGE.md #1.
    _assert_past_only(bureau, "DAYS_CREDIT", "bureau")
    _assert_past_only(bureau_balance, "MONTHS_BALANCE", "bureau_balance")
    _assert_past_only(prev, "DAYS_DECISION", "previous_application")
    _assert_past_only(pos, "MONTHS_BALANCE", "pos_cash_balance")
    _assert_past_only(cc, "MONTHS_BALANCE", "credit_card_balance")

    con = duckdb.connect()
    con.register("application", app)
    con.register("bureau", bureau)
    con.register("bureau_balance", bureau_balance)
    con.register("previous_application", prev)
    con.register("pos_cash_balance", pos)
    con.register("installments_payments", inst)
    con.register("credit_card_balance", cc)

    bureau_feats = con.sql("""
        SELECT
            SK_ID_CURR,
            COUNT(*) AS bureau_n_credits_total,
            SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS bureau_n_active,
            SUM(CASE WHEN DAYS_CREDIT >= -365 THEN 1 ELSE 0 END) AS bureau_n_credits_12m,
            SUM(CASE WHEN DAYS_CREDIT >= -180 THEN 1 ELSE 0 END) AS bureau_n_credits_6m,
            COALESCE(SUM(AMT_CREDIT_SUM), 0) AS bureau_credit_sum_total,
            COALESCE(SUM(AMT_CREDIT_SUM_DEBT), 0) AS bureau_debt_sum_total,
            COALESCE(SUM(AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(AMT_CREDIT_SUM), 0), NULL) AS bureau_utilization,
            COALESCE(MAX(CREDIT_DAY_OVERDUE), 0) AS bureau_max_days_overdue,
            SUM(CASE WHEN CREDIT_DAY_OVERDUE > 0 THEN 1 ELSE 0 END) AS bureau_n_ever_overdue,
            COALESCE(SUM(CNT_CREDIT_PROLONG), 0) AS bureau_n_prolongations,
            COALESCE(AVG(AMT_ANNUITY), NULL) AS bureau_avg_annuity
        FROM bureau
        GROUP BY SK_ID_CURR
    """).pl()

    bb_joined = con.sql("""
        SELECT b.SK_ID_CURR, bb.MONTHS_BALANCE, bb.STATUS
        FROM bureau_balance bb
        JOIN bureau b USING (SK_ID_BUREAU)
    """)
    con.register("bb_joined", bb_joined)
    bb_feats = con.sql("""
        SELECT
            SK_ID_CURR,
            AVG(CASE WHEN MONTHS_BALANCE >= -3 AND STATUS IN ('1','2','3','4','5') THEN 1.0 ELSE 0.0 END)
                AS bureau_dpd_rate_3m,
            AVG(CASE WHEN MONTHS_BALANCE >= -6 AND STATUS IN ('1','2','3','4','5') THEN 1.0 ELSE 0.0 END)
                AS bureau_dpd_rate_6m,
            AVG(CASE WHEN MONTHS_BALANCE >= -12 AND STATUS IN ('1','2','3','4','5') THEN 1.0 ELSE 0.0 END)
                AS bureau_dpd_rate_12m,
            MAX(CASE WHEN STATUS IN ('1','2','3','4','5') THEN CAST(STATUS AS INTEGER) ELSE 0 END)
                AS bureau_worst_dpd_bucket_ever
        FROM bb_joined
        GROUP BY SK_ID_CURR
    """).pl()

    prev_feats = con.sql("""
        SELECT
            SK_ID_CURR,
            COUNT(*) AS prev_n_applications,
            SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END) AS prev_n_approved,
            SUM(CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END) AS prev_n_refused,
            AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1.0 ELSE 0.0 END) AS prev_approval_rate,
            COALESCE(AVG(AMT_APPLICATION), NULL) AS prev_avg_amt_application,
            SUM(CASE WHEN DAYS_DECISION >= -365 THEN 1 ELSE 0 END) AS prev_n_applications_12m
        FROM previous_application
        GROUP BY SK_ID_CURR
    """).pl()

    pit_filter = "WHERE i.DAYS_INSTALMENT <= 0" if enforce_point_in_time else ""
    inst_joined = con.sql(f"""
        SELECT p.SK_ID_CURR, i.DAYS_INSTALMENT, i.DAYS_ENTRY_PAYMENT, i.AMT_INSTALMENT, i.AMT_PAYMENT
        FROM installments_payments i
        JOIN previous_application p USING (SK_ID_PREV)
        {pit_filter}
    """)
    con.register("inst_joined", inst_joined)
    if enforce_point_in_time:
        _assert_past_only(inst_joined.pl(), "DAYS_INSTALMENT", "inst_joined (post point-in-time filter)")
    inst_feats = con.sql("""
        SELECT
            SK_ID_CURR,
            AVG(CASE WHEN DAYS_INSTALMENT >= -90 THEN
                CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0.0 END END) AS inst_late_rate_3m,
            AVG(CASE WHEN DAYS_INSTALMENT >= -180 THEN
                CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0.0 END END) AS inst_late_rate_6m,
            AVG(CASE WHEN DAYS_INSTALMENT >= -365 THEN
                CASE WHEN DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT THEN 1.0 ELSE 0.0 END END) AS inst_late_rate_12m,
            AVG(GREATEST(DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT, 0)) AS inst_avg_days_late,
            AVG(CASE WHEN AMT_PAYMENT < 0.98 * AMT_INSTALMENT THEN 1.0 ELSE 0.0 END) AS inst_underpay_rate,
            AVG(AMT_PAYMENT / NULLIF(AMT_INSTALMENT, 0)) AS inst_avg_payment_ratio
        FROM inst_joined
        GROUP BY SK_ID_CURR
    """).pl()

    pos_joined = con.sql("""
        SELECT p.SK_ID_CURR, po.MONTHS_BALANCE, po.SK_DPD
        FROM pos_cash_balance po
        JOIN previous_application p USING (SK_ID_PREV)
    """)
    con.register("pos_joined", pos_joined)
    pos_feats = con.sql("""
        SELECT
            SK_ID_CURR,
            AVG(CASE WHEN MONTHS_BALANCE >= -6 THEN CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0.0 END END)
                AS pos_dpd_rate_6m,
            MAX(SK_DPD) AS pos_max_dpd_ever
        FROM pos_joined
        GROUP BY SK_ID_CURR
    """).pl()

    cc_joined = con.sql("""
        SELECT p.SK_ID_CURR, c.MONTHS_BALANCE, c.AMT_BALANCE, c.AMT_CREDIT_LIMIT_ACTUAL, c.SK_DPD
        FROM credit_card_balance c
        JOIN previous_application p USING (SK_ID_PREV)
    """)
    con.register("cc_joined", cc_joined)
    cc_feats = con.sql("""
        SELECT
            SK_ID_CURR,
            AVG(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) AS cc_avg_utilization,
            MAX(AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) AS cc_max_utilization,
            AVG(CASE WHEN MONTHS_BALANCE >= -6 THEN
                (AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) END) -
            AVG(CASE WHEN MONTHS_BALANCE < -6 THEN
                (AMT_BALANCE / NULLIF(AMT_CREDIT_LIMIT_ACTUAL, 0)) END) AS cc_utilization_delta_6m,
            AVG(CASE WHEN SK_DPD > 0 THEN 1.0 ELSE 0.0 END) AS cc_dpd_rate
        FROM cc_joined
        GROUP BY SK_ID_CURR
    """).pl()

    con.close()

    app_ratios = app.with_columns([
        (pl.col("AMT_ANNUITY") / pl.col("AMT_INCOME_TOTAL")).alias("dti_ratio"),
        (pl.col("AMT_CREDIT") / pl.col("AMT_INCOME_TOTAL")).alias("credit_income_ratio"),
        (pl.col("AMT_ANNUITY") / pl.col("AMT_CREDIT")).alias("annuity_credit_ratio"),
        (pl.col("AMT_GOODS_PRICE") / pl.col("AMT_CREDIT")).alias("goods_price_credit_ratio"),
        pl.mean_horizontal(["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]).alias("ext_source_mean"),
        pl.min_horizontal(["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]).alias("ext_source_min"),
        pl.max_horizontal(["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]).alias("ext_source_max"),
        (pl.col("DAYS_EMPLOYED") == 365_243).alias("is_unemployed_or_pensioner"),
        pl.when(pl.col("DAYS_EMPLOYED") == 365_243)
          .then(None)
          .otherwise(-pl.col("DAYS_EMPLOYED") / 365.25)
          .alias("years_employed"),
        (-pl.col("DAYS_BIRTH") / 365.25).alias("age_years"),
    ])

    features = app_ratios
    for feat_df in [bureau_feats, bb_feats, prev_feats, inst_feats, pos_feats, cc_feats]:
        features = features.join(feat_df, on="SK_ID_CURR", how="left")

    count_cols = [c for c in features.columns if c.startswith(("bureau_n_", "prev_n_"))]
    features = features.with_columns([pl.col(c).fill_null(0).cast(pl.Int64) for c in count_cols])

    return features
