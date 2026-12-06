-- Per-quarter match rates for EPC and share of imputed ASHE values (thesis chapter 3).
-- A rising EPC match rate is itself a source of covariate drift: report it.
select
    transaction_quarter,
    count(*)                                                    as n_transactions,
    round(100.0 * avg(has_epc::int), 2)                         as epc_match_pct,
    round(100.0 * avg((epc_floor_area_m2 is not null)::int), 2) as floor_area_available_pct,
    round(100.0 * avg(ashe_is_imputed::int), 2)                 as ashe_imputed_pct
from {{ ref('gold_ml_transactions') }}
group by all
order by transaction_quarter
