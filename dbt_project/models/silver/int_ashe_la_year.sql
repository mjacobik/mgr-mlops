-- ASHE median full-time weekly pay on a complete LAD x year grid for England.
-- Gaps (LAs created by 2019-2023 mergers have no earlier estimates; small LAs are suppressed)
-- are filled with the same-year median of LA medians in the same region: cross-sectional,
-- so no look-ahead. Imputed cells are flagged and reported (analyses/ashe_imputation.sql).
with ashe as (
    select
        coalesce(h.lad_code_target, a.la_code)  as lad_code,
        a.ashe_year,
        a.weekly_pay_median,
        a.weekly_pay_cv_pct
    from {{ ref('stg_ashe') }} as a
    left join {{ ref('lad_code_harmonisation') }} as h
        on a.la_code = h.lad_code_source
    where a.la_code like 'E0%'
),

la_region as (
    select distinct lad_code, rgn_code
    from {{ ref('int_postcodes_england') }}
),

years as (
    select distinct ashe_year from ashe
),

grid as (
    select la_region.lad_code, la_region.rgn_code, years.ashe_year
    from la_region
    cross join years
),

observed as (
    select grid.*, ashe.weekly_pay_median, ashe.weekly_pay_cv_pct
    from grid
    left join ashe
        on grid.lad_code = ashe.lad_code
       and grid.ashe_year = ashe.ashe_year
),

region_year as (
    select rgn_code, ashe_year, median(weekly_pay_median) as region_weekly_pay_median
    from observed
    group by all
)

select
    observed.lad_code || '-' || observed.ashe_year::varchar                    as lad_year_key,
    observed.lad_code,
    observed.rgn_code,
    observed.ashe_year,
    coalesce(observed.weekly_pay_median, region_year.region_weekly_pay_median) as ashe_weekly_pay_median,
    observed.weekly_pay_median is null                                          as ashe_is_imputed,
    observed.weekly_pay_cv_pct                                                  as ashe_weekly_pay_cv_pct
from observed
left join region_year
    on observed.rgn_code = region_year.rgn_code
   and observed.ashe_year = region_year.ashe_year
