-- Data Made Simple managed backend: Supabase PostgreSQL + Auth + private Storage.
-- Run in Supabase SQL Editor. Do not expose the service_role key in Streamlit.

create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  full_name text,
  role text not null default 'ANALYST' check (role in ('ADMIN','ANALYST','VIEWER')),
  created_at timestamptz not null default now()
);

create or replace function public.handle_new_user()
returns trigger language plpgsql security definer set search_path = public
as $$
begin
  insert into public.profiles (id, full_name, role)
  values (new.id, coalesce(new.raw_user_meta_data->>'full_name',''), 'ANALYST')
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created after insert on auth.users
for each row execute procedure public.handle_new_user();

create table if not exists public.datasets (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  name text not null,
  description text default '',
  file_name text not null,
  file_type text not null,
  file_size bigint not null default 0,
  storage_path text not null,
  is_public boolean not null default false,
  row_count bigint not null default 0,
  column_count integer not null default 0,
  columns jsonb,
  stats_json jsonb,
  correlations jsonb,
  insights_text text,
  sample_data jsonb,
  status text not null default 'processing' check (status in ('processing','ready','error')),
  is_demo boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.queries (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  dataset_id uuid not null references public.datasets(id) on delete cascade,
  question_text text not null,
  answer_text text,
  chart_config jsonb,
  table_data jsonb,
  is_saved boolean not null default false,
  created_at timestamptz not null default now()
);

create table if not exists public.dashboards (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  name text not null,
  description text default '',
  config jsonb,
  dataset_ids uuid[] not null default '{}',
  is_template boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists public.reports (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.profiles(id) on delete cascade,
  dataset_id uuid references public.datasets(id) on delete set null,
  name text not null,
  description text default '',
  config jsonb,
  content text,
  status text not null default 'draft' check (status in ('draft','generated','exported')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists datasets_user_id_idx on public.datasets(user_id);
create index if not exists queries_user_id_idx on public.queries(user_id);
create index if not exists queries_dataset_id_idx on public.queries(dataset_id);
create index if not exists dashboards_user_id_idx on public.dashboards(user_id);
create index if not exists reports_user_id_idx on public.reports(user_id);

alter table public.profiles enable row level security;
alter table public.datasets enable row level security;
alter table public.queries enable row level security;
alter table public.dashboards enable row level security;
alter table public.reports enable row level security;

grant select on public.profiles to authenticated;
grant update (full_name, role) on public.profiles to authenticated;
grant select, insert, update, delete on public.datasets to authenticated;
grant select, insert, update, delete on public.queries to authenticated;
grant select, insert, update, delete on public.dashboards to authenticated;
grant select, insert, update, delete on public.reports to authenticated;

-- SECURITY DEFINER helper avoids recursive RLS evaluation when checking admin role.
create or replace function public.current_user_is_admin()
returns boolean
language sql
stable
security definer
set search_path = public
as $$
  select exists (
    select 1 from public.profiles
    where id = auth.uid() and role = 'ADMIN'
  );
$$;

revoke all on function public.current_user_is_admin() from public;
grant execute on function public.current_user_is_admin() to authenticated;

-- A user may read their own profile; admins may read all profiles and manage roles.
create policy "profile read self or admin" on public.profiles for select
using (auth.uid() = id or public.current_user_is_admin());
create policy "profile update admin only" on public.profiles for update
using (public.current_user_is_admin())
with check (public.current_user_is_admin());

create policy "datasets owner access" on public.datasets for all
using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy "queries owner access" on public.queries for all
using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy "dashboards owner access" on public.dashboards for all
using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy "reports owner access" on public.reports for all
using (auth.uid() = user_id) with check (auth.uid() = user_id);

-- Create a PRIVATE bucket. File paths are prefixed by the authenticated user's UUID.
insert into storage.buckets (id, name, public) values ('data-made-simple-datasets','data-made-simple-datasets',false)
on conflict (id) do nothing;
create policy "dataset files owner read" on storage.objects for select
using (bucket_id = 'data-made-simple-datasets' and (storage.foldername(name))[1] = auth.uid()::text);
create policy "dataset files owner insert" on storage.objects for insert
with check (bucket_id = 'data-made-simple-datasets' and (storage.foldername(name))[1] = auth.uid()::text);
create policy "dataset files owner delete" on storage.objects for delete
using (bucket_id = 'data-made-simple-datasets' and (storage.foldername(name))[1] = auth.uid()::text);

-- Bootstrap an administrator manually after signing up:
-- update public.profiles set role = 'ADMIN' where id = '<your-auth-user-uuid>';
