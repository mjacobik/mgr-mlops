-- IMD 2019 must cover exactly the 32,844 English LSOAs (2011 boundaries).
select count(*) as n
from {{ ref('int_lsoa_neighbourhood') }}
having count(*) <> 32844
