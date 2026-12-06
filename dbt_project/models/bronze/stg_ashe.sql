-- Wide Nomis export -> long (la_code, year). Suppressed ('#') and missing ('-') cells become NULL.
{% set years = range(2014, 2023) %}

with src as (
    select *
    from {{ source('raw', 'ashe') }}
    where regexp_matches(la_code, '^[EWSN][0-9]{8}$')
)

{% for y in years %}
select
    la_code,
    la_name,
    {{ y }}                                as ashe_year,
    pay_{{ y }}                            as weekly_pay_raw,
    try_cast(pay_{{ y }} as double)        as weekly_pay_median,
    try_cast(cv_{{ y }} as double)         as weekly_pay_cv_pct
from src
{% if not loop.last %}union all{% endif %}
{% endfor %}
