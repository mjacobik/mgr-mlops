-- Dwelling dimension (transaction grain, optional): EPC attributes for in-scope transactions.
select epc.*
from {{ ref('int_epc_attributes') }} as epc
inner join {{ ref('fct_transactions') }} as f using (transaction_id)
