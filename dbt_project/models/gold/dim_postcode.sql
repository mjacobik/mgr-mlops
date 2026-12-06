-- Location dimension (postcode grain): region, RUC 2011 class and coordinates.
select
    normalized_postcode,
    rgn_code,
    ruc11_class,
    latitude,
    longitude
from {{ ref('int_postcodes_england') }}
