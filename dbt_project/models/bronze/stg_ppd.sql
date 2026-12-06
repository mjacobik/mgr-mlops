-- 1:1 with the raw PPD file; only renaming, typing and id/postcode normalisation.
select
    upper(replace(replace(transaction_id, '{', ''), '}', '')) as transaction_id,
    price,
    cast(date_of_transfer as date)                            as transaction_date,
    nullif(trim(postcode), '')                                as postcode,
    upper(replace(postcode, ' ', ''))                         as normalized_postcode,
    property_type,
    old_new,
    duration,
    ppd_category_type,
    record_status
from {{ source('raw', 'ppd') }}
