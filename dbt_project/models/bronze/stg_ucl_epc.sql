-- UCL PPD-EPC link: typing and id normalisation only (cleaning happens in silver).
-- priceper and price are kept for auditing; both are forbidden as model features.
select
    upper(replace(replace(transactionid, '{', ''), '}', ''))   as transaction_id,
    try_cast(price as bigint)                                  as ucl_price,
    try_cast(priceper as double)                               as priceper,
    try_cast(tfarea as double)                                 as floor_area_m2_raw,
    try_cast(numberrooms as integer)                           as habitable_rooms_raw,
    try_cast(current_energy_efficiency as integer)             as energy_efficiency_current_raw,
    try_cast(potential_energy_efficiency as integer)           as energy_efficiency_potential_raw,
    construction_age_band                                      as construction_age_band_raw,
    classt                                                     as epc_match_class,
    lmk_key                                                    as epc_lmk_key
from {{ source('raw', 'ucl_epc') }}
