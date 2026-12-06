-- Spatial bridge: postcode -> LSOA 2011 / LAD / region / RUC 2011, restricted to England.
-- RUC 2011 is taken from ONSPD at Output Area level (10 classes) and collapsed to the
-- 8-class LSOA scheme: hamlets (F1/F2) are merged into villages (E1/E2).
select
    normalized_postcode,
    lsoa11cd,
    lad_code,
    rgn_code,
    case ruc11ind
        when 'F1' then 'E1'
        when 'F2' then 'E2'
        else nullif(ruc11ind, '')
    end                 as ruc11_class,
    latitude,
    longitude
from {{ ref('stg_onspd') }}
where ctry_code = '{{ var("england_ctry_code") }}'
  and lsoa11cd like 'E01%'
