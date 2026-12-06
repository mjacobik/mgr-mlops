-- Denormalised ML table read by src/mgr_mlops/data. Only columns on the allow-list in
-- configs/base.yaml are used as features; ids, dates and price are kept for slicing/auditing.
select
    f.transaction_id,
    f.transaction_date,
    f.transaction_quarter,
    f.price,
    f.price_segment,
    -- physical (S)
    f.property_type,
    f.is_new_build,
    f.tenure,
    -- location (L)
    p.rgn_code,
    p.ruc11_class,
    p.latitude,
    p.longitude,
    -- neighbourhood (N)
    n.imd_score,
    n.imd_income_score,
    n.imd_employment_score,
    n.imd_education_score,
    n.imd_health_score,
    n.imd_crime_score,
    n.imd_barriers_score,
    n.imd_living_env_score,
    -- income context (N_t), point-in-time lagged
    a.ashe_weekly_pay_median                     as ashe_weekly_pay_lag,
    a.ashe_is_imputed,
    -- dwelling attributes from EPC (S), optional
    e.transaction_id is not null                 as has_epc,
    e.epc_floor_area_m2,
    e.epc_habitable_rooms,
    e.epc_construction_year,
    e.epc_energy_efficiency,
    -- keys (never features)
    f.lsoa11cd,
    f.lad_code
from {{ ref('fct_transactions') }} as f
left join {{ ref('dim_postcode') }} as p using (normalized_postcode)
left join {{ ref('dim_neighbourhood') }} as n using (lsoa11cd)
left join {{ ref('dim_local_authority_year') }} as a on f.ashe_lad_year_key = a.lad_year_key
left join {{ ref('dim_dwelling_epc') }} as e using (transaction_id)
