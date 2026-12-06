{{ config(severity = 'warn') }}
-- Each class should hold ~1/n of a quarter; large deviations signal tie clusters
-- at round prices (document in thesis) or a broken partition.
with counts as (
    select transaction_quarter, price_segment, count(*) as n
    from {{ ref('gold_ml_transactions') }}
    group by transaction_quarter, price_segment
),

shares as (
    select
        transaction_quarter,
        price_segment,
        n * 1.0 / sum(n) over (partition by transaction_quarter) as share
    from counts
)

select *
from shares
where abs(share - 1.0 / {{ var("n_price_segments") }}) > 0.05
