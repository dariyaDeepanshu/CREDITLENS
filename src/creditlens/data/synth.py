"""Schema-faithful synthetic generator for the Home Credit-style multi-table
credit risk dataset.

Design: every applicant has a hidden risk factor R ~ N(0,1) that is NEVER
materialized as a column. All observed fields -- static application fields,
bureau history, previous-application behaviour, monthly balances, and
instalment conduct -- are noisy functions of R. TARGET is itself a noisy
function of R plus a small *direct* effect of REGION_GROUP that is
independent of R. This gives the dataset three properties real portfolios
have and that the rest of the project depends on:

  1. Static application fields alone are only moderately predictive (R with
     noise) -- a plain logistic baseline should land around AUC ~0.70-0.73.
  2. Behavioural aggregates engineered from bureau/instalment history carry
     real incremental signal (also driven by R, with independent noise), so
     a model that actually uses the relational tables should beat the
     baseline by a visible, non-trivial margin -- this is the point of the
     project ("real feature engineering, not df.describe()").
  3. REGION_GROUP has a small TARGET effect that is *not* mediated by R, so
     a naive model trained without fairness constraints will show real,
     measurable disparate impact across regions -- not a contrived one.

We also inject two deliberately-leaky columns (LEAKY_*), built directly from
TARGET, purely so the leakage-audit exercise
(src/creditlens/eval/leakage_experiment.py, docs/LEAKAGE.md) has something
real to catch. They must never reach the feature pipeline.

A second, later-dated "production stream" is generated for the monitoring
simulation with an income-distribution shift and a brand-new region category
introduced partway through, to exercise PSI/KS drift detection.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from creditlens.data.schema import DAYS_EMPLOYED_SENTINEL

RNG_DEFAULT_SEED = 42

REGIONS_TRAIN = ["REGION_A", "REGION_B", "REGION_C", "REGION_D"]
REGION_TARGET_EFFECT = {  # direct, R-independent nudge on default log-odds
    "REGION_A": 0.00,
    "REGION_B": -0.10,
    "REGION_C": 0.35,   # this region is where disparate impact will show up
    "REGION_D": 0.05,
}
REGION_DRIFT_NEW = "REGION_F"  # unseen at training time; appears in prod stream


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _age_band(days_birth: np.ndarray) -> np.ndarray:
    age = -days_birth / 365.25
    bands = np.select(
        [age < 25, age < 35, age < 45, age < 55, age < 65],
        ["18-24", "25-34", "35-44", "45-54", "55-64"],
        default="65+",
    )
    return bands


def _gen_applicants(
    n: int,
    start_date: np.datetime64,
    end_date: np.datetime64,
    rng: np.random.Generator,
    id_offset: int,
    regions: list[str],
    income_multiplier: float = 1.0,
    drift_month_frac: float | None = None,
    drift_region: str | None = None,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Returns (applicants_df, R) where R is the hidden risk factor (kept out
    of the returned dataframe, needed by caller to generate child tables)."""
    ids = np.arange(id_offset, id_offset + n, dtype=np.int64)

    days_span = int((end_date - start_date) / np.timedelta64(1, "D"))
    day_offsets = rng.integers(0, days_span + 1, size=n)
    app_dates = start_date + day_offsets.astype("timedelta64[D]")
    frac_through = day_offsets / max(days_span, 1)

    R = rng.normal(0, 1, size=n)

    # demographics
    days_birth = -rng.integers(21 * 365, 70 * 365, size=n)
    gender = rng.choice(["F", "M"], size=n, p=[0.58, 0.42])
    cnt_children = rng.poisson(0.6, size=n).clip(0, 6)
    family_status = rng.choice(
        ["Married", "Single / not married", "Civil marriage", "Widow", "Separated"],
        size=n, p=[0.55, 0.22, 0.1, 0.07, 0.06],
    )
    education = rng.choice(
        ["Secondary / secondary special", "Higher education", "Incomplete higher",
         "Lower secondary", "Academic degree"],
        size=n, p=[0.65, 0.24, 0.06, 0.04, 0.01],
    )
    housing = rng.choice(
        ["House / apartment", "With parents", "Municipal apartment", "Rented apartment", "Office apartment"],
        size=n, p=[0.7, 0.12, 0.09, 0.06, 0.03],
    )
    occupation = rng.choice(
        ["Laborers", "Sales staff", "Core staff", "Managers", "Drivers",
         "High skill tech staff", "Accountants", "Medicine staff", "Other"],
        size=n,
    )

    # employment: sentinel for pensioners/unemployed (~18%), else negative days
    unemployed = rng.random(n) < 0.18
    days_employed = np.where(
        unemployed,
        DAYS_EMPLOYED_SENTINEL,
        -rng.integers(30, 40 * 365, size=n),
    )
    days_registration = -rng.integers(30, 25 * 365, size=n)
    days_id_publish = -rng.integers(30, 20 * 365, size=n)

    # financials: income and R are (weakly) negatively linked -- lower income,
    # higher risk, but with a lot of independent noise so it's not a giveaway
    base_income = np.exp(rng.normal(11.9, 0.45, size=n))  # ~ median 150k
    # underwriting income drives how big a loan gets sized (credit/annuity) --
    # this is what "true" affordability was assessed against.
    underwriting_income = (base_income * (1 - 0.06 * R).clip(0.5, None)) * income_multiplier
    # reported income is what lands in AMT_INCOME_TOTAL. Ordinarily the same
    # as underwriting income; during the drift window it's inflated 30% on
    # top -- e.g. a self-reported/verification pipeline change -- so DTI and
    # credit-income ratios computed downstream get diluted (look artificially
    # safer) without any change in the applicant's true risk (R). This is
    # what should make realized calibration (not necessarily ranking) decay
    # after the drift point, giving the PSI alert something real to lead.
    income = underwriting_income
    if drift_month_frac is not None:
        shifted = frac_through >= drift_month_frac
        income = np.where(shifted, income * 1.30, income)
    income = income.round(-2)

    credit_amt = (underwriting_income * rng.uniform(1.5, 6.0, size=n)).round(-2)
    annuity = (credit_amt / rng.uniform(8, 30, size=n)).round(1)
    goods_price = (credit_amt * rng.uniform(0.85, 1.0, size=n)).round(-2)

    ext1 = _sigmoid(-0.9 * R + rng.normal(0, 0.6, size=n))
    ext2 = _sigmoid(-1.1 * R + rng.normal(0, 0.5, size=n))
    ext3 = _sigmoid(-0.7 * R + rng.normal(0, 0.7, size=n))
    if drift_month_frac is not None:
        # bureau score vendor recalibration: from the drift point on, the
        # external scores are biased upward (applicants look safer) with no
        # change in true risk (R). Unlike the income relabeling above, this
        # hits the two highest-information-value features in the dataset
        # (EXT_SOURCE_2, EXT_SOURCE_1 -- see docs/LEAKAGE.md-adjacent IV
        # table in reports/tables/woe_information_value.csv) and should
        # produce a real, visible calibration/ranking decay for the
        # monitoring simulation to catch -- not just a benign covariate
        # shift in a feature the model barely uses.
        ext_shift_mask = frac_through >= drift_month_frac
        ext1 = np.where(ext_shift_mask, np.clip(ext1 + 0.18, 0, 1), ext1)
        ext2 = np.where(ext_shift_mask, np.clip(ext2 + 0.22, 0, 1), ext2)
    # realistic missingness
    ext1 = np.where(rng.random(n) < 0.05, np.nan, ext1)
    ext2 = np.where(rng.random(n) < 0.002, np.nan, ext2)
    ext3 = np.where(rng.random(n) < 0.20, np.nan, ext3)

    flag_own_car = rng.choice(["Y", "N"], size=n, p=[0.34, 0.66])
    flag_own_realty = rng.choice(["Y", "N"], size=n, p=[0.69, 0.31])
    contract_type = rng.choice(["Cash loans", "Revolving loans"], size=n, p=[0.9, 0.1])

    if drift_region is not None and drift_month_frac is not None:
        base_regions = [r for r in regions if r != drift_region]
        region = np.array(base_regions)[rng.integers(0, len(base_regions), size=n)]
        shifted = frac_through >= drift_month_frac
        replace_mask = shifted & (rng.random(n) < 0.35)
        region = np.where(replace_mask, drift_region, region)
    else:
        # region assignment correlated with R so REGION_C (higher target
        # effect) is mildly enriched for higher-R applicants -- this is what
        # makes a fairness-blind model's disparity real rather than just a
        # coefficient we hand it.
        region_logits = np.stack([
            0.0 * R, 0.1 * R, 0.35 * R, 0.05 * R,
        ], axis=1) if regions == REGIONS_TRAIN else None
        if region_logits is not None:
            probs = np.exp(region_logits)
            probs = probs / probs.sum(axis=1, keepdims=True)
            cum = np.cumsum(probs, axis=1)
            u = rng.random(n)
            idx = (u[:, None] < cum).argmax(axis=1)
            region = np.array(regions)[idx]
        else:
            region = np.array(regions)[rng.integers(0, len(regions), size=n)]

    df = pl.DataFrame({
        "SK_ID_CURR": ids,
        "APPLICATION_DATE": app_dates,
        "CODE_GENDER": gender,
        "AGE_BAND": _age_band(days_birth),
        "DAYS_BIRTH": days_birth,
        "CNT_CHILDREN": cnt_children,
        "NAME_FAMILY_STATUS": family_status,
        "NAME_EDUCATION_TYPE": education,
        "NAME_HOUSING_TYPE": housing,
        "OCCUPATION_TYPE": occupation,
        "DAYS_EMPLOYED": days_employed,
        "DAYS_REGISTRATION": days_registration,
        "DAYS_ID_PUBLISH": days_id_publish,
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit_amt,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods_price,
        "EXT_SOURCE_1": ext1,
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
        "FLAG_OWN_CAR": flag_own_car,
        "FLAG_OWN_REALTY": flag_own_realty,
        "NAME_CONTRACT_TYPE": contract_type,
        "REGION_GROUP": region,
    })
    df = df.with_columns([
        pl.col("EXT_SOURCE_1").fill_nan(None),
        pl.col("EXT_SOURCE_2").fill_nan(None),
        pl.col("EXT_SOURCE_3").fill_nan(None),
    ])
    return df, R


def _gen_bureau(applicants: pl.DataFrame, R: np.ndarray, rng: np.random.Generator, id_start: int):
    ids = applicants["SK_ID_CURR"].to_numpy()
    app_dates = applicants["APPLICATION_DATE"].to_numpy()
    n = len(ids)

    n_credits = rng.poisson(np.clip(1.8 + 0.7 * R, 0.1, None)).clip(0, 12)
    total = int(n_credits.sum())
    if total == 0:
        return pl.DataFrame(), pl.DataFrame()

    owner_idx = np.repeat(np.arange(n), n_credits)
    owner_id = ids[owner_idx]
    owner_app_date = app_dates[owner_idx]
    owner_R = R[owner_idx]

    bureau_id = np.arange(id_start, id_start + total, dtype=np.int64)
    days_credit = -rng.integers(30, 2500, size=total)
    credit_duration = rng.integers(180, 2000, size=total)
    days_credit_enddate = days_credit + credit_duration

    active_p = _sigmoid(-0.5 + 0.4 * owner_R)
    credit_active = np.where(
        rng.random(total) < active_p, "Active",
        np.where(rng.random(total) < 0.85, "Closed", "Sold"),
    )
    credit_type = rng.choice(
        ["Consumer credit", "Credit card", "Car loan", "Mortgage", "Microloan"],
        size=total, p=[0.55, 0.25, 0.08, 0.05, 0.07],
    )

    sum_credit = np.exp(rng.normal(10.5, 1.0, size=total))
    utilization = _sigmoid(0.6 * owner_R + rng.normal(0, 0.5, size=total))
    sum_debt = np.where(credit_active == "Active", sum_credit * utilization, 0.0)
    overdue_p = _sigmoid(-1.5 + 1.2 * owner_R)
    day_overdue = np.where(rng.random(total) < overdue_p, rng.integers(1, 200, size=total), 0)
    max_overdue = np.where(day_overdue > 0, sum_debt * rng.uniform(0.02, 0.3, size=total), 0.0)
    cnt_prolong = rng.poisson(np.clip(0.1 + 0.15 * owner_R.clip(0, None), 0, None)).clip(0, 5)
    annuity = np.where(rng.random(total) < 0.6, sum_credit / rng.uniform(6, 36, size=total), np.nan)

    bureau = pl.DataFrame({
        "SK_ID_BUREAU": bureau_id,
        "SK_ID_CURR": owner_id,
        "CREDIT_ACTIVE": credit_active,
        "CREDIT_TYPE": credit_type,
        "DAYS_CREDIT": days_credit,
        "DAYS_CREDIT_ENDDATE": days_credit_enddate,
        "CREDIT_DAY_OVERDUE": day_overdue,
        "AMT_CREDIT_SUM": sum_credit.round(2),
        "AMT_CREDIT_SUM_DEBT": sum_debt.round(2),
        "AMT_CREDIT_MAX_OVERDUE": max_overdue.round(2),
        "CNT_CREDIT_PROLONG": cnt_prolong,
        "AMT_ANNUITY": np.round(annuity, 2),
        "_OWNER_APP_DATE": owner_app_date,
    })

    # bureau_balance: monthly history strictly BEFORE the bureau record's
    # DAYS_CREDIT origin isn't required in the real schema (MONTHS_BALANCE is
    # relative to the current application anyway), but we keep it bounded so
    # aggregation windows (3/6/12mo) have real month-granularity data to chew on.
    months_history = rng.integers(1, 30, size=total)
    bb_owner_R = np.repeat(owner_R, months_history)
    bb_bureau_id = np.repeat(bureau_id, months_history)
    starts = -months_history
    months_balance = np.concatenate([np.arange(s, 0) for s in starts])
    dpd_p = _sigmoid(-1.0 + 1.3 * bb_owner_R)
    is_dpd = rng.random(len(months_balance)) < dpd_p
    bucket = np.where(
        is_dpd,
        rng.choice(["1", "2", "3", "4", "5"], size=len(months_balance)),
        "0",
    )
    status = np.where(rng.random(len(months_balance)) < 0.15, "C", bucket)
    bureau_balance = pl.DataFrame({
        "SK_ID_BUREAU": bb_bureau_id,
        "MONTHS_BALANCE": months_balance,
        "STATUS": status,
    })
    bureau = bureau.drop("_OWNER_APP_DATE")
    return bureau, bureau_balance


def _gen_previous(applicants: pl.DataFrame, R: np.ndarray, rng: np.random.Generator, id_start: int):
    ids = applicants["SK_ID_CURR"].to_numpy()
    n = len(ids)

    n_prev = rng.poisson(np.clip(1.3 + 0.3 * R, 0.05, None)).clip(0, 8)
    total = int(n_prev.sum())
    if total == 0:
        return (pl.DataFrame(), pl.DataFrame(), pl.DataFrame(), pl.DataFrame())

    owner_idx = np.repeat(np.arange(n), n_prev)
    owner_id = ids[owner_idx]
    owner_R = R[owner_idx]

    prev_id = np.arange(id_start, id_start + total, dtype=np.int64)
    days_decision = -rng.integers(30, 2200, size=total)
    approve_p = _sigmoid(0.8 - 0.9 * owner_R)
    status = np.where(
        rng.random(total) < approve_p, "Approved",
        np.where(rng.random(total) < 0.5, "Refused", "Cancelled"),
    )
    amt_application = np.exp(rng.normal(10.8, 0.8, size=total))
    amt_credit = amt_application * np.where(status == "Approved", 1.0, 0.0)
    contract_type = rng.choice(["Cash loans", "Consumer loans", "Revolving loans"], size=total)

    previous_application = pl.DataFrame({
        "SK_ID_PREV": prev_id,
        "SK_ID_CURR": owner_id,
        "DAYS_DECISION": days_decision,
        "NAME_CONTRACT_STATUS": status,
        "NAME_CONTRACT_TYPE": contract_type,
        "AMT_APPLICATION": amt_application.round(2),
        "AMT_CREDIT": amt_credit.round(2),
    })

    approved_mask = status == "Approved"
    approved_prev_id = prev_id[approved_mask]
    approved_owner_R = owner_R[approved_mask]
    approved_credit = amt_credit[approved_mask]
    approved_days_decision = days_decision[approved_mask]
    n_appr = len(approved_prev_id)

    # instalments_payments: each approved previous loan gets a handful of
    # instalments; lateness / underpayment scale with R -- this is the
    # richest behavioural signal in the dataset.
    n_instalments = rng.integers(4, 24, size=n_appr)
    tot_inst = int(n_instalments.sum())
    inst_prev_id = np.repeat(approved_prev_id, n_instalments)
    inst_owner_R = np.repeat(approved_owner_R, n_instalments)
    inst_credit = np.repeat(approved_credit, n_instalments)
    inst_base_day = np.repeat(approved_days_decision, n_instalments)
    inst_number = np.concatenate([np.arange(1, k + 1) for k in n_instalments])
    days_instalment = inst_base_day + inst_number * 30
    late_days = rng.exponential(np.clip(3 + 8 * inst_owner_R.clip(0, None), 1, None))
    late_p = _sigmoid(-1.2 + 1.5 * inst_owner_R)
    is_late = rng.random(tot_inst) < late_p
    days_entry_payment = days_instalment + np.where(is_late, late_days, -rng.uniform(0, 3, size=tot_inst))
    amt_instalment = (inst_credit / np.maximum(np.repeat(n_instalments, n_instalments), 1)).round(2)
    underpay_p = _sigmoid(-1.5 + 1.3 * inst_owner_R)
    underpay = rng.random(tot_inst) < underpay_p
    amt_payment = np.where(
        underpay, amt_instalment * rng.uniform(0.4, 0.95, size=tot_inst), amt_instalment,
    ).round(2)

    installments_payments = pl.DataFrame({
        "SK_ID_PREV": inst_prev_id,
        "NUM_INSTALMENT_NUMBER": inst_number,
        "DAYS_INSTALMENT": days_instalment,
        "DAYS_ENTRY_PAYMENT": days_entry_payment.round(0),
        "AMT_INSTALMENT": amt_instalment,
        "AMT_PAYMENT": amt_payment,
    })

    # POS_CASH_balance for a subset of approved consumer/cash loans
    pos_mask = rng.random(n_appr) < 0.6
    pos_prev_id = approved_prev_id[pos_mask]
    pos_owner_R = approved_owner_R[pos_mask]
    n_months_pos = rng.integers(1, 20, size=len(pos_prev_id))
    tot_pos = int(n_months_pos.sum())
    pos_prev_rep = np.repeat(pos_prev_id, n_months_pos)
    pos_R_rep = np.repeat(pos_owner_R, n_months_pos)
    pos_months_balance = np.concatenate([np.arange(-k, 0) for k in n_months_pos])
    sk_dpd = np.where(rng.random(tot_pos) < _sigmoid(-1.3 + 1.2 * pos_R_rep),
                       rng.integers(1, 90, size=tot_pos), 0)
    pos_cash_balance = pl.DataFrame({
        "SK_ID_PREV": pos_prev_rep,
        "MONTHS_BALANCE": pos_months_balance,
        "CNT_INSTALMENT_FUTURE": rng.integers(0, 24, size=tot_pos),
        "SK_DPD": sk_dpd,
        "NAME_CONTRACT_STATUS": np.where(rng.random(tot_pos) < 0.9, "Active", "Completed"),
    })

    # credit_card_balance for the revolving subset
    cc_mask = (contract_type[approved_mask] == "Revolving loans") | (rng.random(n_appr) < 0.15)
    cc_prev_id = approved_prev_id[cc_mask]
    cc_owner_R = approved_owner_R[cc_mask]
    cc_credit = approved_credit[cc_mask]
    n_months_cc = rng.integers(1, 20, size=len(cc_prev_id))
    tot_cc = int(n_months_cc.sum())
    cc_prev_rep = np.repeat(cc_prev_id, n_months_cc)
    cc_R_rep = np.repeat(cc_owner_R, n_months_cc)
    cc_limit_rep = np.repeat(cc_credit, n_months_cc)
    cc_months_balance = np.concatenate([np.arange(-k, 0) for k in n_months_cc])
    cc_util = _sigmoid(0.5 * cc_R_rep + rng.normal(0, 0.4, size=tot_cc))
    amt_balance = (cc_limit_rep * cc_util).round(2)
    credit_card_balance = pl.DataFrame({
        "SK_ID_PREV": cc_prev_rep,
        "MONTHS_BALANCE": cc_months_balance,
        "AMT_BALANCE": amt_balance,
        "AMT_CREDIT_LIMIT_ACTUAL": cc_limit_rep.round(2),
        "SK_DPD": np.where(rng.random(tot_cc) < _sigmoid(-1.4 + 1.1 * cc_R_rep),
                            rng.integers(1, 90, size=tot_cc), 0),
    })

    return previous_application, installments_payments, pos_cash_balance, credit_card_balance


def _gen_portfolio_dynamics(applicants: pl.DataFrame, R: np.ndarray, rng: np.random.Generator) -> pl.DataFrame:
    """Adds three operational / post-hoc columns consumed only by the stretch
    analyses (docs/REJECT_INFERENCE.md, docs/SURVIVAL.md). None are model
    features -- all three are listed in schema.DISALLOWED_MODEL_FEATURES and
    excluded from the Feast serving schema.

    Called last in generate_dataset (after every other rng draw) so it cannot
    perturb any existing table -- the champion / calibration / fairness /
    monitoring numbers in docs/MODEL_CARD.md are unchanged by it.

      HIST_APPROVED   bool  -- did the incumbent legacy scorecard approve this
                               applicant. The incumbent keys on *observed*
                               fields only (EXT_SOURCE_2, credit/income,
                               income) plus independent noise and accepts the
                               top ~70%. Because those fields correlate with
                               the hidden risk factor R, the rejected slice is
                               enriched for true risk and under-covers part of
                               feature space -- the selection bias that reject
                               inference exists to correct.
      MONTHS_ON_BOOK  int   -- observed follow-up length in months (loan age
                               at the data cut), 1..24, independent of risk.
      DEFAULT_EVENT   int8  -- 1 iff this applicant's default (only possible
                               when TARGET == 1) fell within MONTHS_ON_BOOK,
                               else 0 (right-censored). TARGET keeps its
                               "defaults eventually" meaning; survival analysis
                               uses the (MONTHS_ON_BOOK, DEFAULT_EVENT) pair,
                               so some TARGET == 1 rows are censored non-events.
    """
    n = applicants.height
    ext2 = applicants["EXT_SOURCE_2"].fill_null(0.5).to_numpy()
    income = np.maximum(applicants["AMT_INCOME_TOTAL"].to_numpy(), 1.0)
    credit = applicants["AMT_CREDIT"].to_numpy()
    target = applicants["TARGET"].to_numpy()

    # --- incumbent legacy scorecard: observed fields only, no access to R ---
    credit_income = credit / income
    incumbent_score = (
        1.6 * (ext2 - 0.5)
        - 0.35 * (np.log(credit_income) - np.log(np.median(credit_income)))
        + 0.25 * (np.log(income) - np.log(np.median(income)))
        + rng.normal(0, 0.6, size=n)
    )
    hist_approved = incumbent_score >= np.quantile(incumbent_score, 0.30)

    # --- follow-up length: loan age at the data cut, risk-independent ---
    months_on_book = rng.integers(1, 25, size=n).astype(np.int64)

    # --- time to default for eventual defaulters: exponential hazard whose
    # mean shrinks with R, so riskier applicants default sooner ---
    scale = np.clip(11.0 - 2.2 * R, 2.0, 24.0)
    latent_default_month = np.clip(np.ceil(rng.exponential(scale)), 1, 120).astype(np.int64)
    default_event = ((target == 1) & (latent_default_month <= months_on_book)).astype(np.int8)
    months_on_book = np.where(default_event == 1, latent_default_month, months_on_book).astype(np.int64)

    return applicants.with_columns([
        pl.Series("HIST_APPROVED", hist_approved),
        pl.Series("MONTHS_ON_BOOK", months_on_book),
        pl.Series("DEFAULT_EVENT", default_event),
    ])


def _finalize_target(applicants: pl.DataFrame, R: np.ndarray, rng: np.random.Generator) -> pl.DataFrame:
    region = applicants["REGION_GROUP"].to_numpy()
    region_effect = np.array([REGION_TARGET_EFFECT.get(r, 0.0) for r in region])
    unemployed = (applicants["DAYS_EMPLOYED"].to_numpy() == DAYS_EMPLOYED_SENTINEL).astype(float)

    logit = -2.55 + 1.15 * R + 0.35 * unemployed + region_effect + rng.normal(0, 0.55, size=len(R))
    p = _sigmoid(logit)
    target = (rng.random(len(p)) < p).astype(np.int8)

    credit = applicants["AMT_CREDIT"].to_numpy()
    leaky_paid = np.where(
        target == 0,
        credit * rng.uniform(0.95, 1.05, size=len(credit)),
        credit * rng.uniform(0.2, 0.6, size=len(credit)),
    ).round(2)
    leaky_status = np.where(target == 0, "Closed", "Written-off")

    return applicants.with_columns([
        pl.Series("TARGET", target),
        pl.Series("LEAKY_TOTAL_PAID_AFTER_DECISION", leaky_paid),
        pl.Series("LEAKY_FINAL_LOAN_STATUS", leaky_status),
    ])


def generate_dataset(
    n_train_pool: int = 40_000,
    n_prod: int = 10_000,
    seed: int = RNG_DEFAULT_SEED,
) -> dict[str, pl.DataFrame]:
    """Generates the full multi-table dataset.

    Returns a dict of table name -> polars DataFrame, plus 'application' has
    an extra boolean-like split hint column dropped by callers (none here --
    splitting is purely a function of APPLICATION_DATE, done downstream).
    """
    rng = np.random.default_rng(seed)

    train_apps, train_R = _gen_applicants(
        n_train_pool,
        np.datetime64("2017-01-01"), np.datetime64("2018-12-31"),
        rng, id_offset=100_000, regions=REGIONS_TRAIN,
    )
    prod_apps, prod_R = _gen_applicants(
        n_prod,
        np.datetime64("2019-01-01"), np.datetime64("2019-12-31"),
        rng, id_offset=100_000 + n_train_pool, regions=REGIONS_TRAIN + [REGION_DRIFT_NEW],
        drift_month_frac=0.5, drift_region=REGION_DRIFT_NEW,
    )

    applicants = pl.concat([train_apps, prod_apps])
    R = np.concatenate([train_R, prod_R])
    applicants = _finalize_target(applicants, R, rng)

    bureau, bureau_balance = _gen_bureau(applicants, R, rng, id_start=500_000)
    previous_application, installments_payments, pos_cash_balance, credit_card_balance = _gen_previous(
        applicants, R, rng, id_start=900_000,
    )

    # last, so it perturbs no other table (see _gen_portfolio_dynamics docstring)
    applicants = _gen_portfolio_dynamics(applicants, R, rng)

    is_prod = applicants["SK_ID_CURR"] >= (100_000 + n_train_pool)

    return {
        "application": applicants,
        "bureau": bureau,
        "bureau_balance": bureau_balance,
        "previous_application": previous_application,
        "pos_cash_balance": pos_cash_balance,
        "installments_payments": installments_payments,
        "credit_card_balance": credit_card_balance,
        "_is_prod_mask": is_prod,
    }
