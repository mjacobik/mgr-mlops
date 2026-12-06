-- Standard residential market transactions within the study period (AGENTS.md §6.4).
select
    transaction_id,
    price,
    transaction_date,
    cast(year(transaction_date) as varchar) || 'Q' || cast(quarter(transaction_date) as varchar)
                                                   as transaction_quarter,
    normalized_postcode,
    property_type,
    old_new = 'Y'                                  as is_new_build,
    duration                                       as tenure
from {{ ref('stg_ppd') }}
where ppd_category_type = 'A'
  and property_type in ('D', 'S', 'T', 'F')
  and record_status <> 'D'
  and transaction_date between cast('{{ var("study_start_date") }}' as date)
                           and cast('{{ var("study_end_date") }}' as date)
  and normalized_postcode is not null
