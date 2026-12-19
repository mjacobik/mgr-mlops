-- Audit trail of the cleaning funnel (step descriptions: seed ppd_exclusion_steps): one row per PPD record in the study period, with the
-- FIRST filter it fails (NULL = kept all the way to fct_transactions). The checks mirror
-- int_ppd_transactions and fct_transactions exactly, in this order; the singular test
-- assert_exclusion_audit_matches_fact keeps them in sync.
-- Browse: select * from silver.int_ppd_exclusions where exclusion_step = 6 limit 100;
with ppd as (
    select *
    from {{ ref('stg_ppd') }}
    where transaction_date between cast('{{ var("study_start_date") }}' as date)
                               and cast('{{ var("study_end_date") }}' as date)
),

onspd as (
    select normalized_postcode, ctry_code, lsoa11cd
    from {{ ref('stg_onspd') }}
),

imd as (
    select lsoa11cd from {{ ref('int_lsoa_neighbourhood') }}
),

checked as (
    select
        ppd.transaction_id,
        ppd.transaction_date,
        ppd.price,
        ppd.postcode,
        ppd.property_type,
        ppd.ppd_category_type,
        ppd.record_status,
        onspd.ctry_code,
        onspd.lsoa11cd,
        case
            when ppd.ppd_category_type is distinct from 'A' then 1
            when coalesce(ppd.property_type, '') not in ('D', 'S', 'T', 'F') then 2
            when ppd.record_status is null or ppd.record_status = 'D' then 3
            when ppd.normalized_postcode is null then 4
            when onspd.normalized_postcode is null then 5
            when onspd.ctry_code is distinct from '{{ var("england_ctry_code") }}' then 6
            when onspd.lsoa11cd is null or onspd.lsoa11cd not like 'E01%' then 7
            when imd.lsoa11cd is null then 8
        end as exclusion_step
    from ppd
    left join onspd on ppd.normalized_postcode = onspd.normalized_postcode
    left join imd on onspd.lsoa11cd = imd.lsoa11cd
)

select
    checked.*,
    steps.exclusion_reason
from checked
left join {{ ref('ppd_exclusion_steps') }} as steps using (exclusion_step)
