"""Human-readable adverse-action reason text for the model's engineered
features. Returning the top-3 SHAP contributors as plain English is a
regulatory requirement in real lending (US ECOA/Reg B "statement of specific
reasons", UK equivalent under the Consumer Credit Act / FCA rules) -- a
model that can only say "score = 0.31" is not compliant on its own.

Templates are written from the applicant's perspective, phrased as reasons
*for* the score being high (i.e. reasons to reject/price up), which is what
adverse-action notices require. Falls back to a generic templated string for
any engineered feature not explicitly covered here, so the API never fails
to return a reason -- it just returns a less polished one.
"""
from __future__ import annotations

REASON_TEMPLATES: dict[str, str] = {
    "ext_source_mean": "Weak overall external credit reference score",
    "ext_source_min": "At least one external credit reference score is low",
    "ext_source_max": "External credit reference scores are consistently low",
    "EXT_SOURCE_1": "External credit reference score 1 is low",
    "EXT_SOURCE_2": "External credit reference score 2 is low",
    "EXT_SOURCE_3": "External credit reference score 3 is low",
    "dti_ratio": "High requested repayment amount relative to income",
    "credit_income_ratio": "High requested credit amount relative to income",
    "annuity_credit_ratio": "Short implied repayment term relative to credit amount",
    "goods_price_credit_ratio": "Loan amount requested exceeds typical goods financing ratio",
    "is_unemployed_or_pensioner": "Applicant not currently in active employment",
    "years_employed": "Short length of time in current employment",
    "DAYS_EMPLOYED": "Short length of time in current employment",
    "age_years": "Applicant age outside the typical low-risk range",
    "DAYS_BIRTH": "Applicant age outside the typical low-risk range",
    "DAYS_REGISTRATION": "Recent change of registered address",
    "DAYS_ID_PUBLISH": "Recent change to identity document on file",
    "bureau_n_credits_total": "High number of existing credit accounts on file",
    "bureau_n_active": "High number of currently active credit accounts",
    "bureau_utilization": "High utilisation of existing credit lines",
    "bureau_max_days_overdue": "History of overdue payments on existing credit accounts",
    "bureau_n_ever_overdue": "Multiple instances of overdue payments on file",
    "bureau_n_prolongations": "History of requesting credit term extensions",
    "bureau_dpd_rate_3m": "Recent (3-month) delinquency on existing credit accounts",
    "bureau_dpd_rate_6m": "Recent (6-month) delinquency on existing credit accounts",
    "bureau_dpd_rate_12m": "Delinquency on existing credit accounts in the last 12 months",
    "bureau_worst_dpd_bucket_ever": "Past severe delinquency on an existing credit account",
    "bureau_credit_sum_total": "High total existing credit exposure",
    "bureau_debt_sum_total": "High total existing outstanding debt",
    "bureau_avg_annuity": "High existing committed repayment obligations",
    "prev_n_applications": "High number of previous credit applications",
    "prev_n_refused": "Previous credit application(s) were declined",
    "prev_approval_rate": "Low approval rate on previous credit applications",
    "prev_avg_amt_application": "High average amount requested on previous applications",
    "inst_late_rate_3m": "Recent (3-month) late repayments on prior instalment loans",
    "inst_late_rate_6m": "Late repayments on prior instalment loans in the last 6 months",
    "inst_late_rate_12m": "Late repayments on prior instalment loans in the last 12 months",
    "inst_avg_days_late": "History of paying instalments after the due date",
    "inst_underpay_rate": "History of paying less than the scheduled instalment amount",
    "inst_avg_payment_ratio": "Instalment payments below the scheduled amount",
    "pos_dpd_rate_6m": "Recent delinquency on point-of-sale/cash loan repayments",
    "pos_max_dpd_ever": "History of severe delinquency on a point-of-sale/cash loan",
    "cc_avg_utilization": "High average credit card utilisation",
    "cc_max_utilization": "High peak credit card utilisation",
    "cc_utilization_delta_6m": "Rising credit card utilisation over the last 6 months",
    "cc_dpd_rate": "History of missed credit card payments",
    "AMT_INCOME_TOTAL": "Income level relative to requested credit amount",
    "AMT_CREDIT": "High requested credit amount",
    "AMT_ANNUITY": "High requested repayment instalment amount",
    "CNT_CHILDREN": "Number of dependants relative to income",
}


def reason_text(feature_name: str) -> str:
    if feature_name in REASON_TEMPLATES:
        return REASON_TEMPLATES[feature_name]
    pretty = feature_name.replace("_", " ").strip().capitalize()
    return f"Model factor: {pretty}"
