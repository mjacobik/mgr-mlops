-- Postcode bridge columns with vintage-neutral names. When the ONSPD edition changes,
-- only this model needs updating (e.g. lad26cd -> lad27cd).
-- Terminated postcodes (doterm not null) are KEPT: PPD 2015-2023 references postcodes retired since.
select
    upper(replace(pcds, ' ', ''))                                                      as normalized_postcode,
    pcds                                                                               as postcode,
    doterm                                                                             as terminated_yyyymm,
    ctry26cd                                                                           as ctry_code,
    rgn26cd                                                                            as rgn_code,
    lad26cd                                                                            as lad_code,
    lsoa11cd,
    ruc11ind,
    -- ONSPD uses 99.999999 / 0 as placeholders for postcodes without a grid reference
    case when try_cast(lat as double) between 49 and 61 then try_cast(lat as double) end   as latitude,
    case when try_cast(long as double) between -9 and 3 then try_cast(long as double) end as longitude
from {{ source('raw', 'onspd') }}
