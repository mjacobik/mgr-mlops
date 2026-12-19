-- Cleaning funnel for thesis chapter 3: rows remaining after each filter, one filter per step.
-- Steps 1-8 come from silver.int_ppd_exclusions (browse excluded rows there by exclusion_step).
-- The EPC lines at the end are enrichment, not filters: transactions without EPC are kept.
-- Run: dbt compile --select cleaning_funnel, then execute the compiled SQL in DuckDB.
with counts as (
    select exclusion_step, count(*) as n
    from {{ ref('int_ppd_exclusions') }}
    group by all
),

audit as (
    -- every defined step, also those that exclude nothing
    select s.exclusion_step, s.exclusion_reason, coalesce(c.n, 0) as n
    from {{ ref('ppd_exclusion_steps') }} as s
    left join counts as c using (exclusion_step)
),

totals as (
    select
        (select count(*) from {{ ref('stg_ppd') }})          as n_raw,
        (select sum(n) from counts)                          as n_period
),

steps as (
    select
        a.exclusion_step                                     as step,
        a.exclusion_reason                                   as filter_excludes,
        a.n                                                  as n_excluded,
        t.n_period - sum(a.n) over (order by a.exclusion_step) as n_remaining
    from audit as a
    cross join totals as t
),

funnel as (
    select -1 as step, 'All PPD records (1995 onwards)' as filter_excludes,
           null::bigint as n_excluded, n_raw as n_remaining
    from totals
    union all
    select 0, 'Outside study period 2015-2023', n_raw - n_period, n_period from totals
    union all
    select step, filter_excludes, n_excluded, n_remaining from steps
    union all
    select 9, 'Enrichment: linked EPC (UCL)', null,
           (select count(*) from {{ ref('dim_dwelling_epc') }})
    union all
    select 10, 'Enrichment: plausible floor area', null,
           (select count(*) from {{ ref('dim_dwelling_epc') }} where epc_floor_area_m2 is not null)
)

select
    step,
    filter_excludes,
    n_excluded,
    n_remaining,
    round(100.0 * n_remaining / (select n_period from totals), 2) as pct_of_study_period
from funnel
order by step
