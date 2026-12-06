-- Which LAD x year cells of ASHE were imputed with the regional median.
select lad_code, rgn_code, list(ashe_year order by ashe_year) as imputed_years
from {{ ref('int_ashe_la_year') }}
where ashe_is_imputed
group by all
order by lad_code
