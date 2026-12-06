-- Cleaned dwelling attributes from the UCL PPD-EPC link. Implausible values become NULL;
-- the transaction itself is never dropped here (EPC is LEFT JOINed onto the PPD spine).
-- NOTE: the linked EPC may have been lodged AFTER the sale (see docs/data_sources.md);
-- structural attributes (area, rooms, age) are low-risk, energy efficiency is not.
select
    transaction_id,
    case
        when floor_area_m2_raw between {{ var("epc_floor_area_min_m2") }} and {{ var("epc_floor_area_max_m2") }}
        then floor_area_m2_raw
    end                                                       as epc_floor_area_m2,
    case
        when habitable_rooms_raw between {{ var("epc_rooms_min") }} and {{ var("epc_rooms_max") }}
        then habitable_rooms_raw
    end                                                       as epc_habitable_rooms,
    -- Lower bound of the construction age band; plain years are used as-is.
    case
        when construction_age_band_raw ilike '%before 1900%' then 1899
        else try_cast(regexp_extract(construction_age_band_raw, '(\d{4})', 1) as integer)
    end                                                       as epc_construction_year,
    case
        when energy_efficiency_current_raw between 1 and 100 then energy_efficiency_current_raw
    end                                                       as epc_energy_efficiency,
    epc_match_class
from {{ ref('stg_ucl_epc') }}
