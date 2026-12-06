-- Fact table: one English standard residential transaction 2015-2023.
-- The label is computed HERE, after the England filter, within each quarter only:
-- price_segment = ceil(CUME_DIST * n) - 1 (ties share a class; NTILE is forbidden).
with tx as (
    select * from {{ ref('int_ppd_transactions') }}
),

pc as (
    select * from {{ ref('int_postcodes_england') }}
),

nb as (
    select lsoa11cd from {{ ref('int_lsoa_neighbourhood') }}
),

in_scope as (
    select
        tx.*,
        pc.lsoa11cd,
        pc.lad_code
    from tx
    inner join pc on tx.normalized_postcode = pc.normalized_postcode
    inner join nb on pc.lsoa11cd = nb.lsoa11cd
)

select
    transaction_id,
    transaction_date,
    year(transaction_date)                                       as transaction_year,
    transaction_quarter,
    normalized_postcode,
    lsoa11cd,
    lad_code,
    lad_code || '-' || (year(transaction_date) - {{ var("ashe_lag_years") }})::varchar
                                                                 as ashe_lad_year_key,
    property_type,
    is_new_build,
    tenure,
    price,
    least(
        cast(ceil(
            cume_dist() over (partition by transaction_quarter order by price)
            * {{ var("n_price_segments") }}
        ) as integer) - 1,
        {{ var("n_price_segments") }} - 1
    )                                                            as price_segment  -- 0 budget, 1 mid, 2 premium
from in_scope
