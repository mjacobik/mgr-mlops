-- Income context dimension (LAD x year grain) from ASHE.
select
    lad_year_key,
    lad_code,
    ashe_year,
    ashe_weekly_pay_median,
    ashe_is_imputed,
    ashe_weekly_pay_cv_pct
from {{ ref('int_ashe_la_year') }}
