-- Anti-leakage: ASHE joined to a transaction must come from year y - ashe_lag_years.
select f.transaction_id
from {{ ref('fct_transactions') }} as f
inner join {{ ref('dim_local_authority_year') }} as a
    on f.ashe_lad_year_key = a.lad_year_key
where a.ashe_year <> f.transaction_year - {{ var("ashe_lag_years") }}
