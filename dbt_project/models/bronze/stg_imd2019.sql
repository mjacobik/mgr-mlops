-- IMD 2019: overall score + the 7 domain SCORES (ranks/deciles intentionally dropped:
-- they duplicate the scores and would split TreeSHAP attribution between correlated columns).
select
    "LSOA code (2011)"                                     as lsoa11cd,
    "Local Authority District code (2019)"                 as lad19cd,
    "Index of Multiple Deprivation (IMD) Score"            as imd_score,
    "Income Score (rate)"                                  as imd_income_score,
    "Employment Score (rate)"                              as imd_employment_score,
    "Education, Skills and Training Score"                 as imd_education_score,
    "Health Deprivation and Disability Score"              as imd_health_score,
    "Crime Score"                                          as imd_crime_score,
    "Barriers to Housing and Services Score"               as imd_barriers_score,
    "Living Environment Score"                             as imd_living_env_score
from {{ source('raw', 'imd2019') }}
