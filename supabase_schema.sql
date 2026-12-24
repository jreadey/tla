-- Schema for tla's optional per-half-turn replay sync to Supabase.
-- See tla/supabase_sink.py (desktop) and web/js/supabase_sink.js (web)
-- for the two writers; both push the same shape here.
--
-- Run this once in the Supabase SQL editor for the project whose URL/anon
-- key get passed to --supabase-url/--supabase-key (desktop) or baked into
-- the web build's config (see web/js/main.js).
--
-- Uses the anon key for both desktop and web -- see supabase_sink.py's
-- own module docstring for why that's the right call here (the web
-- build ships this key in plain JS regardless, so there is no privileged
-- key left to protect; the real boundary is this table's RLS policy).

-- player_a_user_id/player_b_user_id identify each *seat*, for the whole
-- game -- not who wrote a given row. Plain text, not a `uuid` foreign key
-- to auth.users: a seat is either a real logged-in user's auth.users.id
-- (once that's wired up -- see tla/supabase_sink.py's own docstring),
-- or one of two reserved pseudo-ids that are never real auth.users rows:
--   'ai'   -- that seat is AI-controlled
--   'anon' -- a human seat with no logged-in user attached (true for
--             every game today -- neither the desktop app nor the web
--             build checks for a session yet)
-- Repeated on every row of a game (not just 'initial') so any single row
-- is self-describing -- no join needed to find out who's in a game.
create table if not exists tla_events (
  id bigint generated always as identity primary key,
  game_id uuid not null,
  seq integer not null,
  type text not null check (type in ('initial', 'half_turn', 'final')),
  player_a_user_id text not null default 'anon',
  player_b_user_id text not null default 'anon',
  payload jsonb not null,
  created_at timestamptz not null default now(),
  unique (game_id, seq)
);

alter table tla_events enable row level security;

-- RLS policies only ever *restrict* access on top of ordinary Postgres
-- grants -- they don't grant anything themselves. Most Supabase projects
-- come with anon/authenticated already granted broad privileges on
-- everything in `public` by default, which is why this step is easy to
-- miss -- but if a project doesn't have that (seen in practice: a fresh
-- insert attempt failing with `42501 permission denied for table
-- tla_events`, even with the policy below in place), these are required
-- for the policies to have anything to apply to.
grant usage on schema public to anon, authenticated;
grant select, insert on tla_events to anon;

-- Anyone (including an anonymous browser tab) may append a record to any
-- game. There's nothing sensitive in a record (hex positions, ship
-- stats, turn numbers, and today's player_a_user_id/player_b_user_id
-- values -- always 'ai' or 'anon', never a real credential) -- so a
-- public insert-only policy is an acceptable trust model for this table,
-- the same way a public comment form would be. Revisit this once a real
-- auth.users id can land in those two columns.
create policy "tla_events anon insert" on tla_events
  for insert
  to anon
  with check (true);

-- Read access is for the eventual multiplayer sync (one client reading
-- the other's moves for the same game_id) -- not used yet, but the
-- per-half-turn granularity was chosen specifically so this table can
-- serve that later without a schema change.
create policy "tla_events anon select" on tla_events
  for select
  to anon
  using (true);

-- No update/delete policy is created, so neither is possible for the
-- anon role (RLS defaults to deny) -- a record, once written, is
-- immutable from the client side.


-- tla_games: one row per game, kept in sync with tla_events by the
-- trigger below -- neither writer (tla/supabase_sink.py,
-- web/js/supabase_sink.js) ever touches this table directly, and
-- neither needs to change for this to exist. Exists so a "my games"
-- listing page is a single plain SELECT instead of aggregating
-- across every half-turn row of every game each time it loads.
create table if not exists tla_games (
  game_id uuid primary key,
  player_a_user_id text not null default 'anon',
  player_b_user_id text not null default 'anon',
  started_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  turn_number integer not null default 1,
  -- Count of half_turn rows seen so far -- a literal "how many moves"
  -- figure, distinct from turn_number (one full turn = two half-turns).
  half_turn_count integer not null default 0,
  -- PlayerId (1 or 2) once the game has a winner; null while in progress
  -- (there's no 'final' row yet) or if it never finished.
  winner integer
);

alter table tla_games enable row level security;

grant select on tla_games to anon;

-- Read-only for the anon role: every write happens through the trigger
-- function below (security definer, so it isn't subject to this policy
-- at all) -- there is deliberately no insert/update/delete policy here,
-- so a client can never write to this table directly, only to
-- tla_events.
create policy "tla_games anon select" on tla_games
  for select
  to anon
  using (true);

-- Derives tla_games from whatever just landed in tla_events -- an
-- `initial` row creates the summary (or any row, defensively, if
-- `initial` was somehow lost or arrives late); a `half_turn` row bumps
-- half_turn_count and refreshes turn_number; a `final` row sets winner.
-- `security definer` so this runs with the function owner's privileges
-- (needed to write to tla_games, which anon has no write policy for),
-- regardless of which role actually performed the triggering insert;
-- `set search_path` is standard hardening for a security definer
-- function, so it can't be tricked by a session-local search_path.
create or replace function tla_sync_game_summary()
returns trigger
security definer
set search_path = public, pg_temp
language plpgsql as $$
begin
  insert into tla_games (
    game_id, player_a_user_id, player_b_user_id, started_at, updated_at,
    turn_number, half_turn_count, winner
  )
  values (
    new.game_id,
    new.player_a_user_id,
    new.player_b_user_id,
    new.created_at,
    new.created_at,
    coalesce((new.payload->>'turn_number')::integer, 1),
    case when new.type = 'half_turn' then 1 else 0 end,
    case when new.type = 'final' then (new.payload->>'winner')::integer else null end
  )
  on conflict (game_id) do update set
    updated_at = new.created_at,
    turn_number = coalesce((new.payload->>'turn_number')::integer, tla_games.turn_number),
    half_turn_count = tla_games.half_turn_count + (case when new.type = 'half_turn' then 1 else 0 end),
    winner = case when new.type = 'final' then (new.payload->>'winner')::integer else tla_games.winner end,
    player_a_user_id = new.player_a_user_id,
    player_b_user_id = new.player_b_user_id;
  return new;
end;
$$;

create or replace trigger tla_events_sync_game_summary
  after insert on tla_events
  for each row execute function tla_sync_game_summary();

-- Example "my games" listing query, once a real auth.users id can land
-- in player_a_user_id/player_b_user_id:
--
--   select * from tla_games
--   where player_a_user_id = auth.uid()::text or player_b_user_id = auth.uid()::text
--   order by started_at desc;
