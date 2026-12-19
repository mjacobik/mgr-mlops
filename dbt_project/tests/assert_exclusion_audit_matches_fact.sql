-- The audit and the real pipeline must agree: records the audit keeps are exactly the
-- transactions in fct_transactions. Returns a row if the two sets differ.
with kept as (
    select transaction_id from {{ ref('int_ppd_exclusions') }} where exclusion_step is null
),

fact as (
    select transaction_id from {{ ref('fct_transactions') }}
),

diff as (
    (select transaction_id, 'kept by audit, missing in fact' as problem from kept
     except select transaction_id, 'kept by audit, missing in fact' from fact)
    union all
    (select transaction_id, 'in fact, excluded by audit' from fact
     except select transaction_id, 'in fact, excluded by audit' from kept)
)

select * from diff
