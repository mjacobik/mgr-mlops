-- Anti-leakage / correctness: within each quarter, a higher segment never contains
-- a cheaper transaction than a lower segment. Fails if labels were computed across quarters.
with bounds as (
    select transaction_quarter, price_segment, min(price) as min_p, max(price) as max_p
    from {{ ref('gold_ml_transactions') }}
    group by all
)

select lo.*
from bounds as lo
inner join bounds as hi
    on lo.transaction_quarter = hi.transaction_quarter
   and hi.price_segment = lo.price_segment + 1
where lo.max_p >= hi.min_p
