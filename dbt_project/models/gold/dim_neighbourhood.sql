-- Neighbourhood dimension (LSOA 2011 grain): IMD 2019 overall score and 7 domain scores.
select * from {{ ref('int_lsoa_neighbourhood') }}
