-- Neighbourhood dimension at LSOA 2011 grain. RUC 2011 is joined here once downloaded.
select
    imd.lsoa11cd,
    imd.imd_score,
    imd.imd_income_score,
    imd.imd_employment_score,
    imd.imd_education_score,
    imd.imd_health_score,
    imd.imd_crime_score,
    imd.imd_barriers_score,
    imd.imd_living_env_score
from {{ ref('stg_imd2019') }} as imd
