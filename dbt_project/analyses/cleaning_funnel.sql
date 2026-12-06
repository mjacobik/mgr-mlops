-- Row counts at each cleaning step (thesis chapter 3). Run: dbt compile, then execute in DuckDB.
with ppd as (select * from {{ ref('stg_ppd') }})

select 1 as step, 'raw PPD records' as description, count(*) as n_rows from ppd
union all
select 2, 'in study period 2015-2023', count(*) from ppd
where transaction_date between cast('{{ var("study_start_date") }}' as date) and cast('{{ var("study_end_date") }}' as date)
union all
select 3, '+ category A, types D/S/T/F, not deleted', count(*) from {{ ref('int_ppd_transactions') }}
union all
select 4, '+ English postcode with LSOA 2011 and IMD 2019', count(*) from {{ ref('fct_transactions') }}
union all
select 5, '+ linked EPC (UCL)', count(*) from {{ ref('dim_dwelling_epc') }}
order by step
