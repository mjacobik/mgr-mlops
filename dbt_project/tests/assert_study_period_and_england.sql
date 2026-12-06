-- No rows outside 2015-2023 and none outside England (LSOA 2011 codes start with E01).
select transaction_id
from {{ ref('gold_ml_transactions') }}
where transaction_date < cast('{{ var("study_start_date") }}' as date)
   or transaction_date > cast('{{ var("study_end_date") }}' as date)
   or lsoa11cd not like 'E01%'
